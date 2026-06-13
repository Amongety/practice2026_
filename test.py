"""
СТАБИЛЬНАЯ ВЕРСИЯ — распознавание поз деталей (PPF + ICP по глубине + RGB).
====================================================================

Что работает (детерминированно, o3d seed=0):
  • Поиск по ВСЕЙ сцене: plane-removal + DBSCAN, крупные «блобы» (фон, склеивший
    детали) разбиваются плоскостью + рекластером.
  • Отсев чужих объектов: shape-gate (габариты OBB) + MIN_SURF (видимая сторона
    модели на глубине) + NSIGN_MAX (знак нормалей против флипнутого ложняка).
  • Ориентация верх/низ: с одного depth-кадра неразрешима, поэтому определяется по
    RGB (блик на выпуклой спинке, p90) и чинится точным 180° вокруг длинной оси.
  • Финальная посадка: GICP по своему кластеру + узкая point-to-plane полировка
    по СЫРЫМ (непрорежённым) точкам → ~3 мм.
  • Все настраиваемые под реальную камеру параметры — в блоке «НАСТРАИВАЕМЫЕ
    ПАРАМЕТРЫ» в начале ppf_debug и в аргументах вызова внизу файла.

ИЗВЕСТНОЕ ОГРАНИЧЕНИЕ:
  • Наклон ИЗ ПЛОСКОСТИ у части деталей (короткая ось до ~30° от нормали стола).
    У открытой рамки в частичном одиночном кадре наклонённая поза имеет такой же
    низкий rmse, как верная, а надёжной нормали грани из данных не извлечь
    (средняя нормаль → направление обзора; RANSAC → нестабилен; PCA → размазана).
    Любая авто-доводка наклона заваливает и правильные детали — поэтому НЕ делается.
    Ждать реальную камеру (плотнее данные) ИЛИ включить flat-прайор, если в проде
    детали гарантированно лежат плоско.
"""
import argparse
import sys
import time
import keyboard
from typing import Tuple, Optional
import numpy as np
from pathlib import Path
import math
import cv2
import open3d as o3d
import copy
import os
from concurrent.futures import ProcessPoolExecutor
import pose_pipeline as pp

# Тёплый persistent ProcessPool: создаётся ОДИН раз (initializer строит Static —
# модель+PPF — в каждом воркере), переиспользуется между кадрами. spawn-старт
# амортизируется по кадрам (в one-shot — разовый). Глобал, т.к. ppf_debug может
# вызываться многократно (поток кадров с реальной камеры).
_POOL = None


def _get_pool(cfg, workers):
    """Создаёт (если нужно) тёплый пул и ДОЖИДАЕТСЯ готовности воркеров."""
    global _POOL
    if _POOL is None:
        # Душим внутреннюю многопоточность open3d/BLAS в ДЕТЯХ: ставим env в
        # родителе ДО spawn (дети наследуют при импорте). 6 проц × 6 нитей = 36
        # на 6 ядрах = oversubscription, поэтому 1 нить на воркер.
        os.environ['OMP_NUM_THREADS'] = '1'
        os.environ['MKL_NUM_THREADS'] = '1'
        os.environ['OPENBLAS_NUM_THREADS'] = '1'
        _POOL = ProcessPoolExecutor(max_workers=workers,
                                    initializer=pp.init_worker, initargs=(cfg,))
        # Прогрев: ждём, пока каждый воркер построит Static (иначе первая
        # настоящая задача заплатит за инициализацию).
        list(_POOL.map(pp.warmup_ping, range(workers)))
    return _POOL


# Конвейер распознавания (build_static/build_frame/detect_best_in/run_cluster +
# Numba-eval + скореры) живёт в pose_pipeline.py — единый источник и для
# последовательного пути, и для воркеров ProcessPool. См. там.


def simThreadFunc():
    from coppeliasim.lib import (
        appDir,
        simInitialize,
        simLoop,
        simDeinitialize,
    )
    import coppeliasim.bridge

    def simStart():
        if sim.getSimulationState() == sim.simulation_stopped:
            sim.startSimulation()

    def simStep():
        if sim.getSimulationState() != sim.simulation_stopped:
            t = sim.getSimulationTime()
            while t == sim.getSimulationTime():
                simLoop(None, 0)

    def simStop():
        while sim.getSimulationState() != sim.simulation_stopped:
            sim.stopSimulation()
            simLoop(None, 0)

    def getPictureCamera():
        rgb, rgbRes = sim.getVisionSensorImg(rgbObject)
        depth, depthRes = sim.getVisionSensorDepth(depthObject)

        wRgb, hRgb = rgbRes
        wDepth, hDepth = depthRes

        rgb = np.frombuffer(rgb, dtype=np.uint8)
        rgb = rgb.reshape((hRgb, wRgb, 3))

        depth = np.frombuffer(depth, dtype=np.float32)
        depth = depth.reshape((hDepth, wDepth))

        return rgb, depth

    # ──────────────────────────────────────────────────────────────────────
    # Вспомогательные функции (вне ppf_debug, чтобы не плодить вложенность)
    # ──────────────────────────────────────────────────────────────────────
    def obb_extent(pc):
        """Размеры ориентированного bbox (инвариантны к повороту детали).
        AABB зависит от ориентации — деталь на боку и стоящая ровно дают
        разные AABB, из-за чего отбор кластеров путает похожий мусор."""
        try:
            return sorted(pc.get_oriented_bounding_box().extent)
        except Exception:
            return sorted(pc.get_axis_aligned_bounding_box().get_extent())

    def ppf_debug(
        depth_picture: np.ndarray,
        model_path: str,
        resolution: Tuple[int, int],
        fov_rad: float,
        is_orthographic: bool,
        ortho_size: float,
        near_clip: float = 0.01,
        far_clip: float = 10.0,
        model_scale: float = 1.5,
        voxel_size: float = 0.01,
        skip_preprocessing: bool = False,
        rgb: Optional[np.ndarray] = None
    ) -> Optional[np.ndarray]:

        width, height = resolution
        print("\n" + "=" * 100)
        print("PPF + ICP — metric space (meters), normal-aware pose selection")
        print("=" * 100)

        # Детерминизм: фиксируем глобальный seed open3d — RANSAC в segment_plane
        # иначе даёт РАЗНЫЕ плоскости прогон-к-прогону → скачут оставшиеся точки,
        # размеры кластеров, входы PPF и итоговые позы. С фиксом результат
        # воспроизводим, и пороги (в т.ч. RGB верх/низ) можно надёжно настроить.
        o3d.utility.random.seed(0)

        # ════════════════════════════════════════════════════════════════════
        # НАСТРАИВАЕМЫЕ ПАРАМЕТРЫ — основное, что крутить под РЕАЛЬНУЮ КАМЕРУ.
        # (near/far/fov/resolution приходят от камеры; model_path и model_scale —
        #  аргументы вызова внизу файла; voxel_size — тоже аргумент вызова.)
        # ════════════════════════════════════════════════════════════════════
        # ── Сенсор / плоскость опоры ──
        PLANE_DIST = 0.010        # м: допуск RANSAC на плоскость стола ≈ уровень
        #   шума глубины по плоскости. Камера шумнее → поднять (0.015–0.02). Слишком
        #   большой срежет низкие детали вместе со столом.
        VALID_Z_LO, VALID_Z_HI = 0.001, 0.999  # отсечка НОРМИРОВАННОЙ глубины
        #   (0=у камеры, 1=дальний клип). Для сырой МЕТРИЧЕСКОЙ глубины реальной
        #   камеры логику валидности заменить на отсечку по метрам near/far.

        # ── Кластеризация (разделение деталей) ──
        DBSCAN_EPS_FACT = 3.0     # eps = voxel_size × это. Меньше → дробит близкие
        #   детали; больше → склеивает соседние. Крути, если детали слипаются/дробятся.
        DBSCAN_MIN_PTS = 20       # ядро DBSCAN (порог плотности против шума).
        CLUSTER_MIN_PTS = 100     # кластер меньше — шум, пропускаем. Поднять при
        #   шумной камере; опустить, если детали дают мало точек (далеко/мелкие).
        BLOB_FACTOR = 1.8         # кластер крупнее model×это = «блоб» (фон+детали)
        #   → разбиваем плоскостью+рекластером. Меньше — режет агрессивнее.

        # ── Размер/форма (отсев чужих объектов до подгонки) ──
        SHAPE_LO, SHAPE_HI = 0.6, 1.5  # допустимое отношение 2 габаритов кластера
        #   к модели. Сузить (0.7–1.4), если лезут чужие близкого размера; расширить,
        #   если реальная деталь из-за окклюзии/шума не проходит.

        # ── PPF-детектор (по 3D-форме) ──
        PPF_TRAIN = (0.025, 0.05, 60)   # (relSamplingStep, relDistanceStep, numAngles).
        #   Обычно не трогать; подстроить при сильном шуме/иной плотности.
        PPF_MATCH = (1.0 / 2.0, 0.035)  # (relSceneSampleStep, relSceneDistance).
        #   Доля опорных точек сцены под перебор → линейно тянет число гипотез, а с
        #   ними match+coarse-ICP+eval. 1/2 = плотно/надёжно (5/5). 1/3 ПРОБОВАЛИ —
        #   дал ложный позитив (cluster2 принялся как 6-й экземпляр) при выигрыше
        #   всего ~0.5s → плохой размен, НЕ снижать ниже 1/2.
        SPARSE_ICP_N = 150   # точек разреженной модели для per-candidate ICP (приём
        #   HALCON «sparse refinement»). Меньше = быстрее ICP-цикл, но грубее доводка
        #   гипотезы; отбор и финальный refine_final — по полной модели. 100–250.
        PRUNE_TOPK = 0   # приём HALCON «score-and-prune» (top-K сырых поз по geom-
        #   overlap до ICP). ВЫКЛ (0): на этой геометрии не работает — сырой (до-ICP)
        #   overlap не предсказывает качество финальной позы, при K=40 деградировал
        #   cluster3 → ложный up/down-флип; а сам overlap-скоринг 1162 поз стоит ~1.4s
        #   (та же overhead-стена, что eval). Sweet spot «есть отсев + цело качество»
        #   отсутствует. Оставлено флагом для реальной камеры (иное распределение поз).

        # ── Параллелизм по кластерам (ИЗМЕРЕНО: БЕСПОЛЕЗЕН → выключен) ──
        PARALLEL = False       # ПРОВЕРЕНО на 6-ядерной машине: НЕ ускоряет.
        #   Потоки бесполезны (registration_icp держит GIL, бенч 0.86–1.08×).
        #   Процессы тоже: open3d/cv2 (PPF-match/distance/normals) УЖЕ используют
        #   ~4.5 ядра ВНУТРИ каждого кластера. Воркер на 1 ядре делает тяжёлый
        #   кластер ×4.6 дольше (cl3: 0.65s→3.0s), и самый тяжёлый кластер на
        #   1 ядре становится стеной (parallel search 3.05s ≈ cl3-1ядро 3.0s ≈
        #   sequential 3.5s). Снимать лимит нитей → oversubscription (ещё хуже).
        #   Sequential 6.4s УЖЕ оптимален по ядрам. True оставлен для опытов /
        #   реальной камеры (там иное распределение нагрузки). Логика обоих путей
        #   идентична (5/5 байт-в-байт проверено). См. pose_pipeline.py.
        PARALLEL_WORKERS = 6   # = числу физических ядер.

        # ── Гейты приёмки позы (фильтры качества и ложных) ──
        COARSE_GATE = 0.25  # грубый ICP-fitness пред-фильтр (НЕ критерий верности).
        MIN_MATCH = 0.15    # дешёвый пред-фильтр: доля точек модели у поверхности.
        MIN_SURF = 0.45     # ГЛАВНЫЙ фильтр чужих: доля ВИДИМОЙ стороны модели на
        #   наблюдаемой глубине. Чужая рамка без арки даёт ~0.33, реальный корпус
        #   >=0.51. Поднять → строже (риск потерять окклюзированные); опустить →
        #   мягче. На реальной камере (др. шум/плотность) перенастроить.
        MIN_COV = 0.35      # доля точек кластера, накрытых моделью (против неверного
        #   размера/частичной позы).
        MAX_VIOL = 0.30     # доля точек модели ПЕРЕД поверхностью (free-space) —
        #   против боковых/сквозных поз. Камера шумнее → можно чуть поднять.
        MAX_BELOW = 0.10    # доля модели под столом — против проваленных поз.
        NSIGN_MAX = 0.02    # анти-флип ЧУЖОГО объекта по знаку нормалей (верная поза
        #   nsign<0, флип-ложняк >0). Значим ЗНАК, не величина. Если на реальной
        #   камере знак нормалей CAD/сенсора иной — пересмотреть (вплоть до отключения).

        # ── Верх/низ по RGB (ЗАВИСИТ ОТ ОСВЕЩЕНИЯ/МАТЕРИАЛА — КАЛИБРОВАТЬ!) ──
        UPDOWN_P90_THR = 185.0  # АБСОЛЮТНЫЙ порог яркости (p90 проекции детали).
        #   Перевёрнутая деталь выпуклой спинкой вверх ловит зеркальный блик → p90
        #   высокий; правильная (вогнутость вверх) сама себя затеняет → p90 низкий.
        #   На нашей сцене: правильные ~153, перевёрнутая ~212 → порог 185.
        #   АБСОЛЮТНЫЙ (не от медианы сцены) — НЕ ломается, если перевёрнуто
        #   большинство/все детали. Перекалибровать под свет/экспозицию/материал
        #   реальной камеры: снять p90 на заведомо правильной и перевёрнутой детали,
        #   взять середину. Поставить очень большим (напр. 1e9) → классификатор off.
        # ════════════════════════════════════════════════════════════════════

        t0 = time.perf_counter()  # тайминг по стадиям

        # 1. Глубина → облако точек (в метрах)
        z_norm = depth_picture.astype(np.float32)
        z = near_clip + z_norm * (far_clip - near_clip)

        valid_mask = (z_norm > VALID_Z_LO) & (z_norm < VALID_Z_HI) & np.isfinite(z_norm)

        print(f"Clip: near={near_clip:.4f}m  far={far_clip:.4f}m")
        if valid_mask.sum() > 0:
            print(f"Depth (actual meters): [{z[valid_mask].min():.4f}, {z[valid_mask].max():.4f}]")

        if valid_mask.sum() < 2000:
            print("ERROR: Too few valid points")
            return None

        cx, cy = width * 0.5, height * 0.5
        fx = fy = None  # фокус в пикселях (для перспективной проекции видимости)
        v, u = np.indices((height, width))
        u_valid = u[valid_mask].astype(np.float64)
        v_valid = v[valid_mask].astype(np.float64)
        z_valid = z[valid_mask].astype(np.float64)

        if is_orthographic:
            ortho_w = ortho_size * (width / height)
            x = (u_valid - cx) * (ortho_w / width)
            y = (v_valid - cy) * (ortho_size / height)
        else:
            fy = height / (2 * math.tan(fov_rad * 0.5))
            fx = fy
            x = (u_valid - cx) * z_valid / fx
            y = (v_valid - cy) * z_valid / fy

        scene = o3d.geometry.PointCloud()
        scene.points = o3d.utility.Vector3dVector(np.stack([x, y, z_valid], axis=-1))

        # Полноразмерное (НЕ прорежённое) облако — цель для ТОНКОЙ финальной
        # полировки позы. Детекция идёт по 1-см вокселю (быстро), но 1-см решётка
        # ограничивает точность посадки ~полвокселя; по сырым точкам — точнее.
        scene_raw = copy.deepcopy(scene)

        # 2. Предобработка сцены
        scene = scene.voxel_down_sample(voxel_size)

        # Полное облако сцены ДО plane-removal/кластеризации — нужно только
        # для финальной визуализации (распознавание идёт по обрезанной scene).
        scene_full = copy.deepcopy(scene)

        # 3. Модель + PPF — единый конвейер (pose_pipeline.build_static): загрузка,
        # единицы, нормали, прорежение, разреженная модель, обучение PPF,
        # ICP-оснастка, производные пороги. Тот же код, что у воркеров ProcessPool.
        cfg = dict(
            model_path=model_path, model_scale=model_scale, voxel_size=voxel_size,
            PPF_TRAIN=PPF_TRAIN, PPF_MATCH=PPF_MATCH, SPARSE_ICP_N=SPARSE_ICP_N,
            PRUNE_TOPK=PRUNE_TOPK, COARSE_GATE=COARSE_GATE, MIN_MATCH=MIN_MATCH,
            MIN_SURF=MIN_SURF, MIN_COV=MIN_COV, MAX_VIOL=MAX_VIOL, MAX_BELOW=MAX_BELOW,
            NSIGN_MAX=NSIGN_MAX, SHAPE_LO=SHAPE_LO, SHAPE_HI=SHAPE_HI)
        S = pp.build_static(cfg, verbose=True)
        # Алиасы под имена, которыми пользуется остальной main (предобработка,
        # сборка, RGB-флип, полировка, визуализация) — чтобы НЕ менять тот код.
        model = S.model
        model_ds = S.model_ds
        model_fine = S.model_fine
        model_voxel = S.model_voxel
        scene_voxel = S.scene_voxel
        model_diameter = S.model_diameter
        model_extents_sorted = S.model_extents
        model_top2 = S.model_top2
        T_updown = S.T_updown
        eye = S.eye
        est_p2l = S.est_p2l

        # Опорная плоскость: сохраняем уравнение, чтобы потом отбраковывать
        # позы, проваливающиеся под стол.
        plane_n = None
        plane_p0 = None

        # Отдельные облака кластеров (по объекту на кластер). Поиск идёт ПО
        # КАЖДОМУ кластеру отдельно — так PPF не путается на соседних деталях,
        # и плохой кластер не останавливает поиск в остальных.
        scene_cluster_clouds = None

        if not skip_preprocessing:
            try:
                # Сброс seed РОВНО перед RANSAC плоскости: build_static выше мог
                # тронуть глобальный ГСЧ open3d (FPS), а segment_plane должен видеть
                # то же состояние, что и раньше → плоскость/кластеры воспроизводимы.
                o3d.utility.random.seed(0)
                plane_model, inliers = scene.segment_plane(distance_threshold=PLANE_DIST,
                                                           ransac_n=3, num_iterations=500)
                plane_inliers_pc = scene.select_by_index(inliers)
                plane_p0 = np.asarray(plane_inliers_pc.get_center())
                plane_n = np.asarray(plane_model[:3], dtype=np.float64)
                plane_n /= (np.linalg.norm(plane_n) + 1e-12)
                # Нормаль — В СТОРОНУ КАМЕРЫ (камера в origin). plane_p0 — вектор
                # от камеры к плоскости; если нормаль смотрит туда же (от камеры) —
                # разворачиваем. Объекты стоят с этой стороны → signed > 0.
                if plane_n @ plane_p0 > 0:
                    plane_n = -plane_n

                scene_no_floor = scene.select_by_index(inliers, invert=True)
                if len(scene_no_floor.points) > 500:
                    scene = scene_no_floor
                    print(f"After plane removal: {len(scene.points)} points")
                else:
                    print("Plane removal skipped: too few points would remain")

                # Тот же пол убираем из полноразмерного облака (чтобы тонкая
                # полировка не цеплялась за стол под деталью).
                pr = np.asarray(scene_raw.points)
                scene_raw = scene_raw.select_by_index(
                    np.where((pr - plane_p0) @ plane_n > 0.006)[0])
            except Exception as e:
                print(f"Plane removal failed: {e}")

            # Разбиваем сцену на кластеры (объект на кластер) и ищем по ВСЕЙ
            # сцене: берём КАЖДЫЙ кластер с достаточным числом точек, без
            # размерного гейта. Раньше size-gate (0.4..1.6 × модель по одному
            # габариту) срезал слипшиеся/частично окклюзированные настоящие
            # детали, и их приходилось «доставать» понижением MIN_SURF — что
            # тащило мусор. Отбор по форме делает shape-gate в цикле поиска
            # (сравнивает 2 габарита OBB) — он точнее; пол убран plane-removal,
            # шум — порогом по точкам.
            try:
                labels = np.array(scene.cluster_dbscan(
                    eps=voxel_size * DBSCAN_EPS_FACT, min_points=DBSCAN_MIN_PTS))
                valid = labels[labels >= 0]
                if len(valid) > 0:
                    counts = np.bincount(valid)
                    selected = [i for i in range(len(counts)) if counts[i] >= CLUSTER_MIN_PTS]
                    model_max_ext = model_extents_sorted[-1]
                    # Кластер крупнее этого — не одна деталь, а «блоб»: фоновая
                    # поверхность (стена/борт), склеившая несколько деталей.
                    big_thr = model_max_ext * BLOB_FACTOR

                    def split_blob(pc, depth=0):
                        """Блоб = большая планарная поверхность + прилипшие к ней
                        детали. Снимаем доминирующую плоскость ВНУТРИ кластера и
                        пере-кластеризуем остаток; рекурсивно, пока куски не станут
                        размером с деталь. Обычные кластеры возвращаются как есть."""
                        if (obb_extent(pc)[-1] <= big_thr or depth >= 2
                                or len(pc.points) < 200):
                            return [pc]
                        _, inl = pc.segment_plane(PLANE_DIST, 3, 300)
                        if len(inl) < len(pc.points) * 0.20:
                            return [pc]  # нет крупной плоскости внутри — не блоб
                        rest = pc.select_by_index(inl, invert=True)
                        if len(rest.points) < CLUSTER_MIN_PTS:
                            return [pc]
                        sub_labels = np.array(rest.cluster_dbscan(
                            eps=voxel_size * DBSCAN_EPS_FACT, min_points=DBSCAN_MIN_PTS))
                        out = []
                        n_sub = sub_labels.max() + 1 if len(sub_labels) else 0
                        for sl in range(n_sub):
                            sub = rest.select_by_index(np.where(sub_labels == sl)[0])
                            if len(sub.points) >= CLUSTER_MIN_PTS:
                                out.extend(split_blob(sub, depth + 1))
                        return out if out else [pc]

                    if selected:
                        # Сохраняем КАЖДЫЙ кластер отдельным облаком (full-res),
                        # предварительно разбивая блобы на отдельные детали.
                        scene_cluster_clouds = []
                        for i in selected:
                            pc = scene.select_by_index(np.where(labels == i)[0])
                            scene_cluster_clouds.extend(split_blob(pc))
                        scene = scene.select_by_index(np.where(np.isin(labels, selected))[0])
                        print(f"Clusters kept (whole-scene, blobs split): "
                              f"{len(scene_cluster_clouds)} (raw {len(selected)})  "
                              f"pts={[len(c.points) for c in scene_cluster_clouds]}")
                    else:
                        print("No clusters with >=100 pts — keeping full scene")
            except Exception as e:
                print(f"Clustering failed: {e}")

        scene_diameter = np.max(scene.get_axis_aligned_bounding_box().get_extent())
        print(f"Scene extent after preprocessing: {scene_diameter:.4f}m")

        t_pre = time.perf_counter()  # конец предобработки (облако/плоскость/кластеры)

        # Центрируем модель для стабильности PPF
        # Прорежённая сцена — ТОЛЬКО для визуализации (детекция идёт по облакам
        # кластеров; модель/PPF/оснастка уже построены в build_static выше).
        scene_ds = scene.voxel_down_sample(scene_voxel)
        print(f"Scene DS points: {len(scene_ds.points)}")
        if len(scene_ds.points) < 50:
            print("ERROR: Too few scene points after preprocessing")
            return None

        use_vis = (not is_orthographic) and (fx is not None)

        # Кадровый контекст для pose_pipeline (z/маска/плоскость/интринсики) —
        # передаётся в detect/eval. Интринсики фиксированы для реальной камеры.
        F = pp.build_frame(z, valid_mask, plane_n, plane_p0, fx, fy, cx, cy,
                           width, height, use_vis)

        # Дебаг-аккумулятор времён детекции ([prof]). Наполняется в ПОСЛЕДОВАТЕЛЬНОМ
        # пути через pp.run_cluster(..., _prof); в параллельном — в воркерах, не
        # агрегируется (там см. [par]). Ключи пред-инициализированы для печати.
        _prof = {'match': 0.0, 'icpc': 0.0, 'icpf': 0.0, 'eval': 0.0, 'cov': 0.0,
                 'surf': 0.0, 'ncand': 0, 'nscore': 0, 'prune': 0.0}
        t_setup = time.perf_counter()   # модель+PPF готовы (фактически — в build_static)

        # ── Детекция вынесена в pose_pipeline (detect_best_in / refine_final /
        #    run_cluster + scorers + Numba-eval) — единый источник и для
        #    последовательного пути, и для воркеров ProcessPool. ──
        _DETECT_MOVED_TO_POSE_PIPELINE = True
        instance_colors = [
            [1.0, 0.2, 0.2],
            [0.2, 0.9, 0.2],
            [1.0, 0.8, 0.0],
            [0.8, 0.2, 1.0],
            [0.0, 0.8, 0.8],
        ]

        # Источники поиска: КАЖДЫЙ кластер отдельно (по объекту на кластер).
        # Если кластеризация не дала разбиения — ищем по всей сцене.
        search_sources = scene_cluster_clouds if scene_cluster_clouds else [scene]
        print(f"Searching {len(search_sources)} cluster(s) independently")

        # Серый кадр RGB для классификации верх/низ (p90 яркости footprint'а).
        rgb_gray = (rgb.astype(np.float32).mean(axis=2)
                    if (rgb is not None and use_vis) else None)

        def footprint_p90(pose):
            """90-й перцентиль яркости проекции позированной модели в RGB.
            Выпуклая спинка перевёрнутой детали ловит блик → высокий p90."""
            if rgb_gray is None:
                return 0.0
            mm = copy.deepcopy(model_fine)
            mm.transform(pose)
            p = np.asarray(mm.points)
            Z = p[:, 2]
            fr = Z > 1e-4
            u = np.rint(p[:, 0] * fx / Z + cx).astype(np.int64)
            v = np.rint(p[:, 1] * fy / Z + cy).astype(np.int64)
            Hh, Ww = rgb_gray.shape[:2]
            inb = fr & (u >= 0) & (u < Ww) & (v >= 0) & (v < Hh)
            if inb.sum() < 10:
                return 0.0
            return float(np.percentile(rgb_gray[v[inb], u[inb]], 90))

        def _compute_cl_full(cl):
            """Сырые (непрорежённые) точки ИМЕННО этой детали — для финальной
            полировки. В параллельном режиме делается в main (воркерам не нужен
            scene_raw). Логика идентична блоку из process_cluster."""
            pad = voxel_size * 1.5
            aabb = cl.get_axis_aligned_bounding_box()
            aabb_exp = o3d.geometry.AxisAlignedBoundingBox(
                aabb.get_min_bound() - pad, aabb.get_max_bound() + pad)
            sr_local = scene_raw.crop(aabb_exp)
            clf = None
            if len(sr_local.points) > 0:
                d_raw = np.asarray(sr_local.compute_point_cloud_distance(cl))
                clf = sr_local.select_by_index(np.where(d_raw < pad)[0])
            if clf is not None and len(clf.points) >= 100:
                clf.estimate_normals(
                    o3d.geometry.KDTreeSearchParamHybrid(radius=model_voxel * 3, max_nn=30))
                clf.orient_normals_towards_camera_location([0.0, 0.0, 0.0])
            else:
                clf = None
            return clf

        if PARALLEL:
            # Кластеры — независимы → в тёплый ProcessPool (потоки бесполезны: ICP
            # держит GIL). Воркеры считают detect+refine; cl_full/p90/полировка —
            # в main (им нужны scene_raw/rgb). Формат results тот же → merge ниже
            # не меняется.
            cfg = dict(
                model_path=model_path, model_scale=model_scale, voxel_size=voxel_size,
                PPF_TRAIN=PPF_TRAIN, PPF_MATCH=PPF_MATCH, SPARSE_ICP_N=SPARSE_ICP_N,
                PRUNE_TOPK=PRUNE_TOPK, COARSE_GATE=COARSE_GATE, MIN_MATCH=MIN_MATCH,
                MIN_SURF=MIN_SURF, MIN_COV=MIN_COV, MAX_VIOL=MAX_VIOL,
                MAX_BELOW=MAX_BELOW, NSIGN_MAX=NSIGN_MAX,
                SHAPE_LO=SHAPE_LO, SHAPE_HI=SHAPE_HI)
            _tw = time.perf_counter()
            pool = _get_pool(cfg, PARALLEL_WORKERS)
            print(f"[par] pool warmup={time.perf_counter() - _tw:.2f}s (разовый, "
                  f"амортизируется по кадрам)")
            frame_dict = dict(z=z, valid=valid_mask, plane_n=plane_n, plane_p0=plane_p0,
                              fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height,
                              use_vis=use_vis)
            _td = time.perf_counter()
            futs = [pool.submit(pp.worker_run_timed, frame_dict, ci, np.asarray(cl.points))
                    for ci, cl in enumerate(search_sources)]
            timed = [f.result() for f in futs]   # (ci, dur, logs, found)
            _wall = time.perf_counter() - _td
            # восстановим порядок по ci, соберём диагностику времён воркеров
            timed.sort(key=lambda r: r[0])
            raw = [(logs, found) for (_ci, _d, logs, found) in timed]
            _durs = sorted(((d, ci) for ci, d, _l, _f in timed), reverse=True)
            _sumw = sum(d for d, _ in _durs)
            print(f"[par] parallel search={_wall:.2f}s "
                  f"({len(raw)} кластеров на {PARALLEL_WORKERS} воркерах)  "
                  f"сумма_воркеров={_sumw:.2f}s  тяжелейший(1ядро)={_durs[0][0]:.2f}s")
            print("[par] top per-cluster (1 ядро): " +
                  "  ".join(f"cl{ci}={d:.2f}" for d, ci in _durs[:6]))
            results = raw   # (logs, found); p90/cl_full допишем ниже (общий блок)
        else:
            # Последовательный путь (ЭТАЛОН): тот же pose_pipeline.run_cluster, что и
            # воркеры → единый источник логики. + по-кластерный тайминг (справочно).
            results = []
            _ctimes = []
            for ci, cl in enumerate(search_sources):
                _tc0 = time.perf_counter()
                results.append(pp.run_cluster(S, F, ci, cl, _prof))
                _ctimes.append((time.perf_counter() - _tc0, ci, len(cl.points)))
            _ctimes.sort(reverse=True)
            _tot = sum(c[0] for c in _ctimes)
            _heavy = _ctimes[0][0]
            _top = "  ".join(f"cl{ci}={dt:.2f}s({n}pt)" for dt, ci, n in _ctimes[:6])
            print(f"[par] кластеров={len(_ctimes)}  сумма={_tot:.2f}s  "
                  f"тяжелейший={_heavy:.2f}s  потолок_6ядер≈max({_heavy:.2f}, "
                  f"{_tot/6:.2f})={max(_heavy, _tot/6):.2f}s\n[par] top: {_top}")

        # cl_full + p90 — в MAIN для ОБОИХ путей (воркерам не нужны scene_raw/rgb;
        # последовательный путь тоже не считает их в run_cluster). p90 берётся на
        # СТАБИЛЬНОЙ позе ДО полировки.
        for _ci, (_logs, _found) in enumerate(results):
            _clf = _compute_cl_full(search_sources[_ci]) if _found else None
            for _inst in _found:
                _inst['p90'] = footprint_p90(_inst['pose'])
                _inst['cl_full'] = _clf

        # Сборка в порядке кластеров: печать логов + МЕЖкластерный dedup.
        all_poses = []
        inst_centers = []  # центры найденных деталей — для отбраковки дублей
        inst_p90 = []      # p90 яркости на СТАБИЛЬНОЙ (до-полировочной) позе
        inst_clfull = []   # сырые точки детали — для финальной полировки
        for ci in range(len(search_sources)):
            logs, found = results[ci]
            for ln in logs:
                print(ln)
            for inst in found:
                if any(np.linalg.norm(inst['center'] - c) < model_diameter * 0.3
                       for c in inst_centers):
                    print(f"Cluster {ci}: pose (surf={inst['surf']:.3f} "
                          f"cov_after={inst['cov_after']:.3f}) duplicate — skipping")
                    break  # на дубле прекращаем приём из кластера
                all_poses.append(inst['pose'])
                inst_centers.append(inst['center'])
                inst_p90.append(inst['p90'])
                inst_clfull.append(inst['cl_full'])
                print(f"Cluster {ci} inst {inst['sub']}: surf={inst['surf']:.3f} "
                      f"cov={inst['cov']:.3f} -> cov_after={inst['cov_after']:.3f}  "
                      f"nsign={inst['nsign']:+.3f}  rmse={inst['rmse']:.5f} "
                      f"({inst['rmse'] * 1000:.2f} mm)")

        t_search = time.perf_counter()  # конец поиска (PPF+ICP по кластерам)

        if not all_poses:
            print("FAIL: no instances found")
            return []

        print(f"\nTotal instances found: {len(all_poses)}")

        # ── RGB: коррекция «вверх ногами» (ДО полировки) ──
        # Глубина не различает верх/низ (single-view), но RGB различает: выпуклая
        # спинка перевёрнутой детали ловит яркий БЛИК → высокий p90 яркости, а
        # вогнутое седло правильной детали само себя затеняет → p90 ниже и ровный.
        # p90 берём на СТАБИЛЬНОЙ GICP-позе (до полировки — полировка двигает позу
        # и сбивает блик). Деталь с p90 выше АБСОЛЮТНОГО порога = перевёрнута →
        # точный 180° вокруг длинной оси. Порог абсолютный (UPDOWN_P90_THR), а НЕ
        # от медианы сцены: не ломается, если перевёрнуто большинство/все детали.
        if rgb is not None and use_vis:
            for idx in range(len(all_poses)):
                flipped = ""
                if inst_p90[idx] > UPDOWN_P90_THR:
                    all_poses[idx] = all_poses[idx] @ T_updown
                    flipped = "  -> UPSIDE-DOWN, flipped"
                print(f"Inst {idx} ({['red','green','yellow','magenta','cyan'][idx % 5]}): "
                      f"p90={inst_p90[idx]:.1f} (abs thr {UPDOWN_P90_THR:.1f})"
                      f"{flipped}")

        # ── Тонкая полировка по СЫРЫМ точкам (ПОСЛЕ флипа) ──
        # Узкий point-to-plane по полноразмерным точкам детали: убирает сдвиг
        # ~полвокселя (1-см решётка) до уровня сенсора. ТОЛЬКО узкий порог — любой
        # широкий шаг / GICP / правка наклона заваливает детали (открытая рамка с
        # частичными данными даёт низкий rmse и у наклонённой позы; см. заметку
        # tilt-not-resolvable). Задние стенки оболочки отсекаются порогом расстояния.
        for idx in range(len(all_poses)):
            clf = inst_clfull[idx]
            if clf is None:
                continue
            cur = all_poses[idx]
            for thr, it in ((model_voxel * 1.0, 60), (model_voxel * 0.5, 80)):
                mm = copy.deepcopy(model_fine)
                mm.transform(cur)
                rp = o3d.pipelines.registration.registration_icp(
                    mm, clf, thr, eye, est_p2l,
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=it))
                cur = rp.transformation @ cur
            all_poses[idx] = cur

        t_post = time.perf_counter()  # конец верх/низ + полировки
        print(f"\n[timing] preprocess={t_pre - t0:.2f}s  setup={t_setup - t_pre:.2f}s  "
              f"search(PPF+ICP)={t_search - t_setup:.2f}s  post(updown+polish)="
              f"{t_post - t_search:.2f}s  | total={t_post - t0:.2f}s "
              f"(без визуализации)")
        if not PARALLEL:
            # _prof наполняется только в последовательном пути (в воркерах своя
            # копия, не агрегируется). В параллельном см. [par] выше.
            _icp = _prof['icpc'] + _prof['icpf']
            _scor = _prof['eval'] + _prof['cov'] + _prof['surf']
            print(f"[prof] match={_prof['match']:.2f}s  "
                  f"icp-loop={_icp:.2f}s (coarse={_prof['icpc']:.2f} "
                  f"fine={_prof['icpf']:.2f})  scoring={_scor:.2f}s  "
                  f"(eval={_prof['eval']:.2f} cov={_prof['cov']:.2f} "
                  f"surf={_prof['surf']:.2f})  prune={_prof['prune']:.2f}s  "
                  f"| cand={_prof['ncand']} fine-ran={_prof['nscore']}")

        # Визуализация
        # Вся сцена серым фоном + распознанный кластер синим
        scene_full_vis = copy.deepcopy(scene_full)
        scene_full_vis.paint_uniform_color([0.6, 0.6, 0.6])
        scene_vis = copy.deepcopy(scene_ds)
        scene_vis.paint_uniform_color([0.1, 0.5, 1.0])
        geometries = [scene_full_vis, scene_vis]
        # Рисуем ПЛОТНОЙ моделью, а не грубым model_ds (9.7мм воксель, блоки):
        # грубая модель поверх плотной сцены выглядит «съехавшей», даже когда поза
        # верна. Поза та же — меняется только чёткость наложения.
        model_vis = model.voxel_down_sample(model_voxel * 0.25)
        for idx, pose in enumerate(all_poses):
            m = copy.deepcopy(model_vis)
            m.transform(pose)
            m.paint_uniform_color(instance_colors[idx % len(instance_colors)])
            geometries.append(m)

        o3d.visualization.draw_geometries(geometries,
                                          window_name=f"Found {len(all_poses)} instance(s)",
                                          width=1400, height=900)
        return all_poses

    simInitialize(appDir().encode('utf-8'), 0)

    try:
        coppeliasim.bridge.load()

        global sim
        sim = coppeliasim.bridge.require('sim')

        testScene = str(Path(__file__).parent / r'scenes\3Dcamera.ttt')
        sim.loadScene(testScene)

        rgbObject = sim.getObject('/kinect/rgb')
        depthObject = sim.getObject('/kinect/depth')

        simStart()
        simStep()
        simStep()

        rgbPicture, depthPicture = getPictureCamera()

        near_clip = sim.getObjectFloatParam(depthObject, 1000)
        far_clip = sim.getObjectFloatParam(depthObject, 1001)
        resolution = sim.getVisionSensorResolution(depthObject)

        fov_rad = sim.getObjectFloatParam(depthObject, 1004)

        if fov_rad < 0.1:
            print("!!! Камера ОРТОГОНАЛЬНАЯ.")
            is_orthographic = True
            ortho_size = sim.getObjectFloatParam(depthObject, 1005)
        else:
            print(f"Камера ПЕРСПЕКТИВНАЯ. FOV = {math.degrees(fov_rad):.2f}° ({fov_rad:.4f} рад).")
            is_orthographic = False
            ortho_size = 0.0

        # ── ВВОД ОТ КАМЕРЫ (на реальной камере заменить источник этих значений) ──
        # near_clip/far_clip: диапазон глубины сенсора (м). resolution: (W,H).
        # fov_rad: гориз. FOV перспективной камеры. Для реальной камеры взять из её
        # калибровки/SDK. ВАЖНО: проекция строит fx=fy из fov по центру кадра
        # (cx,cy=W/2,H/2) — если у реальной камеры fx≠fy или принципиальная точка
        # смещена, прокинуть настоящие интринсики в ppf_debug (см. построение облака).
        depth_meters = depthPicture.astype(np.float32)
        # cv2.flip(...,0): симулятор отдаёт кадр перевёрнутым по вертикали (origin
        # снизу). У РЕАЛЬНОЙ камеры ориентация кадра может быть другой — проверь,
        # что глубина и RGB совпадают с облаком (иначе убери/поменяй флип).
        depth_meters = cv2.flip(depth_meters, 0)

        # RGB-кадр для классификации верх/низ. Флипаем так же, как глубину, чтобы
        # RGB совпал с облаком. На реальной камере выверить вместе с depth-флипом.
        rgb_save = cv2.flip(rgbPicture, 0)

        best_pose = ppf_debug(
            depth_picture=depth_meters,
            # model_path: путь к CAD-модели детали (.ply). Заменить под свою деталь.
            model_path=str(Path(__file__).parent / "texture" / "gearbox" / "GehaeusePLY.ply"),
            resolution=resolution,
            fov_rad=fov_rad,
            is_orthographic=is_orthographic,
            ortho_size=ortho_size,
            near_clip=near_clip,
            far_clip=far_clip,
            # model_scale: множитель размера модели → метры сцены. Подбери так, чтобы
            # модель ≈ реальной детали (печатается "Model diameter" vs obb кластера).
            # НЕ делай заметно больше реальной: модель > объекта забивает free-space
            # фильтр (viol растёт по ободку). Если PLY уже в метрах нужного размера — 1.0.
            model_scale=1.3,
            # voxel_size (м): шаг прорежения сцены при детекции. Меньше = точнее, но
            # медленнее и шумнее; больше = грубее/устойчивее. Цель — деталь даёт
            # ~сотни точек. Под реальную камеру подобрать по плотности её облака.
            voxel_size=0.01,
            skip_preprocessing=False,
            rgb=rgb_save
        )

        if best_pose and len(best_pose) > 0:
            print(f"\n=== УСПЕХ: Найдено {len(best_pose)} экземпляр(ов) ===")
        else:
            print("\n=== НЕУДАЧА: Объект не распознан ===")

        while not keyboard.is_pressed('escape'):
            rgbPicture, depthPicture = getPictureCamera()
            simStep()
        simStop()

    except Exception:
        import traceback
        print(traceback.format_exc())

    simDeinitialize()


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    if (d := Path(__file__).absolute().parent).name == 'tests':
        sys.path.append(str(d.parent))

    import coppeliasim.cmdopt
    parser = argparse.ArgumentParser(description='CoppeliaSim client.', add_help=False)
    coppeliasim.cmdopt.add(parser)
    args = parser.parse_args()

    options = coppeliasim.cmdopt.read_args(args)

    if args.true_headless:
        simThreadFunc()
    else:
        import threading
        from coppeliasim.lib import simRunGui
        t = threading.Thread(target=simThreadFunc)
        t.start()
        simRunGui(options)
        t.join()