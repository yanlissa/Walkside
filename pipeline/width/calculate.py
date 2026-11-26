from pipeline.width.assignment import (
    edge_to_linestring,
    find_crosswalk_direct_target,
    get_width_work_line_from_edge_result,
    strongly_simplify_assigned_polygon,
)
from pipeline.width.cuts import iterative_local_cuts
from pipeline.width.gap_fill import restore_mask_gaps
from pipeline.width.joint_translation import joint_transfer
from pipeline.width.measurement import (
    calculate_crosswalk_width_for_edge,
    estimate_width_from_narrow_measurements,
    measure_with_plan,
    prepare_measurement_plan,
)
from pipeline.width.mosaic import build_width_context_for_edge, sample_mask
from pipeline.width.polygons import build_better_polygons_from_mask_image
from pipeline.width.skeleton import translate_edge_line
from pipeline.width.sqlite_progress import SQLiteWidthProgress

import cv2
import numpy as np
import shapely


STATUS_TEXT = {
    "no_polygon": "подходящий полигон не найден",
    "translated_edge_mostly_outside_polygon": "перенесённое ребро большей частью находится вне полигона",
    "original_edge_mostly_outside_polygon": "исходное ребро большей частью находится вне полигона",
    "no_measurements": "не удалось получить измерения ширины",
    "no_tiles": "для ребра не найдены тайлы",
    "no_results": "результат расчёта отсутствует",
    "insufficient_mask_width": "маска слишком узкая для надёжного измерения",
}


def reliable_translation_support(edge_result, foreground, known, pixel_size_m):
    info = edge_result.get('assign_info', {})
    line = edge_result.get('translated_edge_line')
    if line is None:
        line = edge_result.get('edge_line')
    if line is None or line.is_empty or line.length <= 0:
        return False
    if (info.get('mean_dot') or 0.0) < 0.95 or info.get('mean_distance') is None:
        return False
    if np.hypot(info.get('shift_dx') or 0.0, info.get('shift_dy') or 0.0) * pixel_size_m > 20.0:
        return False
    distances = np.unique(np.r_[np.arange(0.0, line.length, 2.0), line.length])
    centers = shapely.get_coordinates(shapely.line_interpolate_point(line, distances))
    bounds = np.r_[0.0, (distances[:-1] + distances[1:]) / 2.0, line.length]
    observed = sample_mask(known, centers, False)
    if np.sum(np.diff(bounds) * observed) < 0.7 * line.length:
        return False
    supported = sample_mask(foreground, centers, False).astype(bool) & observed
    if np.sum(np.diff(bounds) * supported) < 0.65 * line.length:
        return False
    return True


def reliable_translation_result(result, foreground, known, pixel_size_m):
    if result.get('width_m') is None:
        return False
    edge_result = result.get('simplified_result', {}).get('edge_result', {})
    if not reliable_translation_support(edge_result, foreground, known, pixel_size_m):
        return False
    info = edge_result.get('assign_info', {})
    if info['mean_distance'] * pixel_size_m > max(1.0, 0.8 * result['width_m']):
        return False
    widths = np.array([m['width_px'] for m in result.get('measurements', []) if m.get('width_px') is not None], dtype=float)
    if len(widths) < 3 or len(widths) < 0.65 * len(result.get('measurements', [])):
        return False
    selected = np.array(result.get('narrow_width_stats', {}).get('selected_widths_px', widths), dtype=float)
    middle = np.median(selected)
    return bool(np.median(np.abs(selected - middle)) <= 0.35 * middle)


def calculate_width_for_edge(edge, sidewalk_polygons, crosswalk_polygons=None, crosswalk_min_ratio=0.3, crosswalk_tolerance=0.0, edge_buffer=10, max_distance=50, step=10, max_width=120, fallback_to_nearest=True, strong_simplify_tolerance=20, angle_threshold=0.0, min_parallel_cos=0.75, split_extension=5, edge_buffer_for_keep=5, min_area_after_split=20, min_removed_area=50, max_removed_area_ratio=0.75, max_cuts=5, min_rel_mae_improvement=0.03, min_valid_ratio=0.5, min_valid_ratio_keep=0.8, local_direction_delta=25.0, max_cut_distance_to_edge=120.0, min_crosswalk_width_m=3.5, pixel_size_m=0.08, translation_pool=None, holes_tree=None, fixed_shift=None, translation_masks=None):
    edge_line = edge_to_linestring(edge)
    crosswalk_target = {'use_crosswalk': False, 'crosswalk_ratio': 0.0, 'crosswalk_polygon': None, 'crosswalk_line': None}

    if crosswalk_polygons:
        crosswalk_target = find_crosswalk_direct_target(
            edge_line=edge_line,
            crosswalk_polygons=crosswalk_polygons,
            min_crosswalk_ratio=crosswalk_min_ratio,
            tolerance=crosswalk_tolerance,
        )

    if crosswalk_target['use_crosswalk']:
        return calculate_crosswalk_width_for_edge(
            edge=edge,
            edge_line=edge_line,
            crosswalk_polygon=crosswalk_target['crosswalk_polygon'],
            crosswalk_line=crosswalk_target['crosswalk_line'],
            crosswalk_ratio=crosswalk_target['crosswalk_ratio'],
            step=step,
            max_width=max_width,
            pixel_size_m=pixel_size_m,
            min_width_m=min_crosswalk_width_m,
        )

    simplified_result = strongly_simplify_assigned_polygon(
        edge=edge,
        sidewalk_polygons=sidewalk_polygons,
        simplify_tolerance=strong_simplify_tolerance,
        edge_buffer=edge_buffer,
        max_distance=max_distance,
        step=step,
        max_width=max_width,
        fallback_to_nearest=fallback_to_nearest,
        translation_pool=translation_pool,
        fixed_shift=fixed_shift,
    )

    if simplified_result['status'] != 'ok':
        return {
            'edge': edge,
            'status': simplified_result['status'],
            'width_m': None,
            'width_px': None,
            'width_mode': 'combined',
            'crosswalk_ratio': crosswalk_target['crosswalk_ratio'],
            'measurements': [],
            'simplified_result': simplified_result,
            'multi_cut_result': None,
        }

    original_polygon = simplified_result['polygon']
    edge_result = simplified_result['edge_result']
    if translation_masks is not None and not reliable_translation_support(edge_result, translation_masks[0], translation_masks[1], pixel_size_m):
        return {'width_m': None}
    work_line = get_width_work_line_from_edge_result(edge_result)

    multi_cut_result = iterative_local_cuts(
        polygon=original_polygon,
        edge_line=work_line,
        step=step,
        max_width=max_width,
        max_cuts=max_cuts,
        simplify_tolerance=strong_simplify_tolerance,
        angle_threshold=angle_threshold,
        min_parallel_cos=min_parallel_cos,
        split_extension=split_extension,
        edge_buffer=edge_buffer_for_keep,
        min_area_after_split=min_area_after_split,
        min_removed_area=min_removed_area,
        max_removed_area_ratio=max_removed_area_ratio,
        local_direction_delta=local_direction_delta,
        max_cut_distance_to_edge=max_cut_distance_to_edge,
        min_valid_ratio=min_valid_ratio,
        min_rel_mae_improvement=min_rel_mae_improvement,
        min_valid_ratio_keep=min_valid_ratio_keep,
    )

    # Разрезы уже подобраны по исходному полигону. Только теперь
    # ограничиваем итоговые локальные ширины внутренними пустотами.
    if holes_tree is not None:
        segments = np.asarray([
            m['intersection'] for m in multi_cut_result['measurements']
            if m['width_px'] is not None
        ], dtype=object)
        if len(segments):
            pairs = holes_tree.query(segments, predicate='intersects')
            if pairs.size:
                relevant_holes = holes_tree.geometries[np.unique(pairs[1])]
                polygon_for_width = multi_cut_result['processed_polygon'].difference(
                    shapely.union_all(relevant_holes)
                )
                plan = prepare_measurement_plan(work_line, step, max_width)
                measurements = measure_with_plan(plan, polygon_for_width)
                multi_cut_result['measurements'] = measurements
                multi_cut_result['widths_px'] = [
                    m['width_px'] for m in measurements if m['width_px'] is not None
                ]

    widths_px = multi_cut_result['widths_px']

    if not widths_px:
        return {
            'edge': edge,
            'status': 'no_measurements',
            'width_m': None,
            'width_px': None,
            'width_mode': 'combined',
            'crosswalk_ratio': crosswalk_target['crosswalk_ratio'],
            'width_polygon': original_polygon,
            'width_line': work_line,
            'measurements': multi_cut_result['measurements'],
            'edge_line': work_line,
            'simplified_result': simplified_result,
            'multi_cut_result': multi_cut_result,
        }

    narrow_width_stats = estimate_width_from_narrow_measurements(
        measurements=multi_cut_result['measurements'],
        pixel_size_m=pixel_size_m,
        lower_quantile=0.15,
        upper_quantile=0.70,
        min_count=3,
    )

    width_px = narrow_width_stats['width_px']
    width_m = narrow_width_stats['width_m']

    if width_px is None:
        width_px = float(np.median(widths_px))
        width_m = round(width_px * pixel_size_m, 2)

    if width_px < 5.0:
        width_px = None
        width_m = None

    return {
        'edge': edge,
        'status': 'ok' if width_m is not None else 'insufficient_mask_width',
        'width_m': width_m,
        'width_px': width_px,
        'width_mode': 'combined',
        'crosswalk_ratio': crosswalk_target['crosswalk_ratio'],
        'width_polygon': original_polygon,
        'width_line': work_line,
        'measurements': multi_cut_result['measurements'],
        'edge_line': work_line,
        'simplified_result': simplified_result,
        'multi_cut_result': multi_cut_result,
        'processed_polygon': multi_cut_result['processed_polygon'],
        'removed_pieces': multi_cut_result['removed_pieces'],
        'cut_lines': multi_cut_result['cut_lines'],
        'num_cuts': multi_cut_result['num_cuts'],
        'quality': multi_cut_result['quality'],
        'narrow_width_stats': narrow_width_stats,
    }


def calculate_widths_for_edges(
    selected_edges,
    mask_mosaic,
    target_colors=((61, 61, 245), (255, 4, 4)),
    min_area=100,
    base_simplify_tolerance=4.0,
    smooth_radius=2,
    edge_buffer=10,
    max_distance=50,
    step=10,
    max_width=120,
    fallback_to_nearest=True,
    strong_simplify_tolerance=20,
    angle_threshold=0.0,
    min_parallel_cos=0.75,
    split_extension=5,
    edge_buffer_for_keep=5,
    min_area_after_split=20,
    min_removed_area=50,
    max_removed_area_ratio=0.75,
    max_cuts=5,
    min_rel_mae_improvement=0.03,
    min_valid_ratio=0.5,
    min_valid_ratio_keep=0.8,
    local_direction_delta=25.0,
    max_cut_distance_to_edge=120.0,
    pixel_size_m=0.08,
    translation_pool=None,
    joint_shift=False,
    restore_gaps=False,
    known_mask=None,
):
    sidewalk_polygons, sidewalk_mask, mask_rgb, sidewalk_holes = build_better_polygons_from_mask_image(
        mask_img=mask_mosaic,
        target_colors=target_colors,
        min_area=min_area,
        simplify_tolerance=base_simplify_tolerance,
        smooth_radius=smooth_radius,
        return_holes=True,
    )
    holes_tree = shapely.STRtree(sidewalk_holes) if sidewalk_holes else None

    crosswalk_polygons, crosswalk_mask, _ = build_better_polygons_from_mask_image(
        mask_img=mask_mosaic,
        target_colors=((255, 4, 4),),
        min_area=min_area,
        simplify_tolerance=base_simplify_tolerance,
        smooth_radius=smooth_radius,
    )

    if joint_shift and known_mask is None:
        known_mask = np.ones(sidewalk_mask.shape, dtype=bool)

    width_results = []

    for edge in selected_edges:
        shift = None
        edge_polygons = sidewalk_polygons
        edge_holes = holes_tree

        if joint_shift:
            line = edge_to_linestring(edge)
            transfer = joint_transfer(
                line=line,
                polygons=sidewalk_polygons,
                foreground=sidewalk_mask,
                known=known_mask,
                pixel_size_m=pixel_size_m,
                translation_pool=translation_pool,
            )
            shift = transfer["vector"]

            if restore_gaps and (transfer["status"] == "translated" or transfer["reason"] == "Выбран нулевой вектор"):
                restored, _ = restore_mask_gaps(
                    mask_mosaic=mask_mosaic,
                    line=translate_edge_line(line, *shift),
                    known=known_mask,
                    pixel_size_m=pixel_size_m,
                )
                if restored is not mask_mosaic:
                    edge_polygons, _, _, holes = build_better_polygons_from_mask_image(
                        mask_img=restored,
                        target_colors=target_colors,
                        min_area=min_area,
                        simplify_tolerance=base_simplify_tolerance,
                        smooth_radius=smooth_radius,
                        return_holes=True,
                    )
                    edge_holes = shapely.STRtree(holes) if holes else None
        width_parameters = dict(
            crosswalk_polygons=crosswalk_polygons,
            crosswalk_min_ratio=0.4,
            crosswalk_tolerance=2.0,
            edge_buffer=edge_buffer,
            max_distance=max_distance,
            step=step,
            max_width=max_width,
            fallback_to_nearest=fallback_to_nearest,
            strong_simplify_tolerance=strong_simplify_tolerance,
            angle_threshold=angle_threshold,
            min_parallel_cos=min_parallel_cos,
            split_extension=split_extension,
            edge_buffer_for_keep=edge_buffer_for_keep,
            min_area_after_split=min_area_after_split,
            min_removed_area=min_removed_area,
            max_removed_area_ratio=max_removed_area_ratio,
            max_cuts=max_cuts,
            min_rel_mae_improvement=min_rel_mae_improvement,
            min_valid_ratio=min_valid_ratio,
            min_valid_ratio_keep=min_valid_ratio_keep,
            local_direction_delta=local_direction_delta,
            max_cut_distance_to_edge=max_cut_distance_to_edge,
            pixel_size_m=pixel_size_m,
            translation_pool=translation_pool,
        )
        width_result = calculate_width_for_edge(edge=edge, sidewalk_polygons=edge_polygons, holes_tree=edge_holes, fixed_shift=shift, **width_parameters)

        if joint_shift and width_result.get('width_m') is None:
            foreground = np.zeros(mask_rgb.shape[:2], dtype=bool)
            for color in target_colors:
                color = np.array(color, dtype=np.uint8)
                foreground |= cv2.inRange(mask_rgb, color, color).astype(bool)
            fallback = calculate_width_for_edge(edge=edge, sidewalk_polygons=sidewalk_polygons, holes_tree=holes_tree, translation_masks=(foreground, known_mask), **width_parameters)
            if reliable_translation_result(fallback, foreground, known_mask, pixel_size_m):
                info = fallback['simplified_result']['edge_result']['assign_info']
                shift = (info['shift_dx'], info['shift_dy'])
                transfer = {'status': 'translated', 'reason': 'Подтверждён перенос по оси фрагмента'}
                width_result = fallback

        if joint_shift:
            width_result.update({
                "shift_dx": shift[0],
                "shift_dy": shift[1],
                "transfer_status": transfer["status"],
                "transfer_reason": transfer["reason"],
            })
        width_results.append(width_result)

    return {
        "width_results": width_results,
        "sidewalk_polygons": sidewalk_polygons,
        "sidewalk_mask": sidewalk_mask,
        "crosswalk_polygons": crosswalk_polygons,
        "crosswalk_mask": crosswalk_mask,
        "mask_rgb": mask_rgb,
    }


def _compact_width_result(result, edge):
    return {
        "edge": edge,
        "status": result.get("status", "no_results"),
        "width_m": result.get("width_m"),
        "width_px": result.get("width_px"),
        "width_mode": result.get("width_mode"),
        "crosswalk_ratio": result.get("crosswalk_ratio"),
        **{
            key: result[key]
            for key in ("shift_dx", "shift_dy", "transfer_status", "transfer_reason")
            if key in result
        },
    }


def _compact_widths(width_results):
    return {
        "width_results": width_results,
        "sidewalk_polygons": None,
        "sidewalk_mask": None,
        "crosswalk_polygons": None,
        "crosswalk_mask": None,
        "mask_rgb": None,
    }


def calculate_widths_by_edge(
    edges,
    edge_tile_index,
    cache_images_dir,
    cache_labels_dir,
    z=20,
    tile_size=256,
    mask_alpha=0.45,
    show_background=False,
    include_outside_edges=True,
    target_colors=((61, 61, 245), (255, 4, 4)),
    min_area=100,
    base_simplify_tolerance=4.0,
    smooth_radius=2,
    edge_buffer=10,
    max_distance=50,
    step=10,
    max_width=120,
    fallback_to_nearest=True,
    strong_simplify_tolerance=20,
    angle_threshold=0.0,
    min_parallel_cos=0.75,
    split_extension=5,
    edge_buffer_for_keep=5,
    min_area_after_split=20,
    min_removed_area=50,
    max_removed_area_ratio=0.75,
    max_cuts=5,
    min_rel_mae_improvement=0.03,
    min_valid_ratio=0.5,
    min_valid_ratio_keep=0.8,
    local_direction_delta=25.0,
    max_cut_distance_to_edge=120.0,
    pixel_size_m=0.08,
    log_callback=None,
    stop_requested=None,
    pause_wait=None,
    progress_callback=None,
    progress_db_path=None,
    progress_run_key=None,
    translation_pool=None,
    joint_shift=False,
    restore_gaps=False,
):
    all_width_results = []
    edge_results = []

    progress_store = None
    if progress_db_path is not None and progress_run_key is not None:
        progress_store = SQLiteWidthProgress(progress_db_path)

        if log_callback is not None:
            cached_count = progress_store.count(progress_run_key)
            if cached_count > 0:
                log_callback(
                    f"В checkpoint найдено результатов ширины: {cached_count}"
                )

    def finish(cancelled):
        if progress_store is not None:
            progress_store.close()

        return {
            "cancelled": cancelled,
            "width_results": all_width_results,
            "edge_results": edge_results,
        }

    total_edges = len(edges)

    if progress_callback is not None:
        progress_callback(0, total_edges)

    for edge_index, edge in enumerate(edges):
        if pause_wait is not None and not pause_wait():
            return finish(True)

        if stop_requested is not None and stop_requested():
            return finish(True)

        edge_tiles = edge_tile_index.get(edge_index, [])
        edge_id = edge.get("properties", {}).get("EdgeId")

        if not edge_tiles:
            edge_results.append({
                "edge_index": edge_index,
                "edge": edge,
                "status": "no_tiles",
                "widths": None,
            })

            if log_callback is not None:
                log_callback(
                    f"Ребро {edge_index + 1}/{len(edges)}: "
                    f"EdgeId={edge_id}, тайлов=0, "
                    f"ширина не вычислена, причина: {STATUS_TEXT['no_tiles']}"
                )

            if progress_callback is not None:
                progress_callback(edge_index + 1, total_edges)
            continue

        cached_result = None
        if progress_store is not None:
            cached_result = progress_store.get(
                progress_run_key,
                edge["feature_idx"],
                edge["part_idx"],
            )

        if cached_result is not None:
            compact_result = {
                "edge": edge,
                **cached_result,
            }
            compact_widths = _compact_widths([compact_result])

            all_width_results.append(compact_result)
            edge_results.append({
                "edge_index": edge_index,
                "edge": edge,
                "status": "ok",
                "widths": compact_widths,
                "checkpoint": True,
            })

            if log_callback is not None:
                if compact_result.get("width_m") is not None:
                    log_callback(
                        f"Ребро {edge_index + 1}/{len(edges)}: "
                        f"EdgeId={edge_id}, тайлов={len(edge_tiles)}, "
                        f"ширина={compact_result['width_m']:.2f} м, checkpoint"
                    )
                else:
                    status = compact_result.get("status", "no_results")
                    status_text = STATUS_TEXT.get(status, status)
                    log_callback(
                        f"Ребро {edge_index + 1}/{len(edges)}: "
                        f"EdgeId={edge_id}, тайлов={len(edge_tiles)}, "
                        f"ширина не вычислена, причина: {status_text}, checkpoint"
                    )

            if progress_callback is not None:
                progress_callback(edge_index + 1, total_edges)
            continue

        width_context = build_width_context_for_edge(
            edge=edge,
            edge_tiles=edge_tiles,
            images_dir=cache_images_dir,
            labels_dir=cache_labels_dir,
            z=z,
            tile_size=tile_size,
            mask_alpha=mask_alpha,
            show_background=show_background,
            include_outside_edges=include_outside_edges,
        )

        if width_context["status"] != "ok":
            edge_results.append({
                "edge_index": edge_index,
                "edge": edge,
                "status": width_context["status"],
                "missing_images": width_context["missing_images"],
                "missing_labels": width_context["missing_labels"],
                "widths": None,
            })

            status = width_context["status"]
            status_text = STATUS_TEXT.get(status, status)

            if log_callback is not None:
                log_callback(
                    f"Ребро {edge_index + 1}/{len(edges)}: "
                    f"EdgeId={edge_id}, тайлов={len(edge_tiles)}, "
                    f"ширина не вычислена, причина: {status_text}"
                )

            if progress_callback is not None:
                progress_callback(edge_index + 1, total_edges)
            continue

        if pause_wait is not None and not pause_wait():
            return finish(True)

        if stop_requested is not None and stop_requested():
            return finish(True)

        known_mask = None
        if joint_shift:
            mosaic = width_context["mosaic_info"]
            known_mask = np.zeros((mosaic["height"], mosaic["width"]), dtype=bool)
            for tile in edge_tiles:
                x = (tile["x"] - mosaic["min_x"]) * tile_size
                y = (tile["y"] - mosaic["min_y"]) * tile_size
                known_mask[y:y + tile_size, x:x + tile_size] = True

        widths = calculate_widths_for_edges(
            selected_edges=width_context["selected_edges"],
            mask_mosaic=width_context["mask_mosaic"],
            target_colors=target_colors,
            min_area=min_area,
            base_simplify_tolerance=base_simplify_tolerance,
            smooth_radius=smooth_radius,
            edge_buffer=edge_buffer,
            max_distance=max_distance,
            step=step,
            max_width=max_width,
            fallback_to_nearest=fallback_to_nearest,
            strong_simplify_tolerance=strong_simplify_tolerance,
            angle_threshold=angle_threshold,
            min_parallel_cos=min_parallel_cos,
            split_extension=split_extension,
            edge_buffer_for_keep=edge_buffer_for_keep,
            min_area_after_split=min_area_after_split,
            min_removed_area=min_removed_area,
            max_removed_area_ratio=max_removed_area_ratio,
            max_cuts=max_cuts,
            min_rel_mae_improvement=min_rel_mae_improvement,
            min_valid_ratio=min_valid_ratio,
            min_valid_ratio_keep=min_valid_ratio_keep,
            local_direction_delta=local_direction_delta,
            max_cut_distance_to_edge=max_cut_distance_to_edge,
            pixel_size_m=pixel_size_m,
            translation_pool=translation_pool,
            joint_shift=joint_shift,
            restore_gaps=restore_gaps,
            known_mask=known_mask,
        )

        edge_width_results = widths["width_results"]
        compact_results = [
            _compact_width_result(result, edge)
            for result in edge_width_results
        ]
        compact_widths = _compact_widths(compact_results)

        all_width_results.extend(compact_results)

        edge_results.append({
            "edge_index": edge_index,
            "edge": edge,
            "status": "ok",
            "widths": compact_widths,
        })

        if progress_store is not None and compact_results:
            progress_store.put(
                progress_run_key,
                edge,
                compact_results[0],
            )

        successful_result = next(
            (
                item
                for item in compact_results
                if item.get("width_m") is not None
            ),
            None,
        )

        if log_callback is not None:
            if successful_result is not None:
                log_callback(
                    f"Ребро {edge_index + 1}/{len(edges)}: "
                    f"EdgeId={edge_id}, тайлов={len(edge_tiles)}, "
                    f"ширина={successful_result['width_m']:.2f} м"
                )
            else:
                status = (
                    compact_results[0].get("status")
                    if compact_results
                    else "no_results"
                )

                status_text = STATUS_TEXT.get(status, status)

                log_callback(
                    f"Ребро {edge_index + 1}/{len(edges)}: "
                    f"EdgeId={edge_id}, тайлов={len(edge_tiles)}, "
                    f"ширина не вычислена, причина: {status_text}"
                )

        del widths
        del width_context
        del edge_width_results

        if progress_callback is not None:
            progress_callback(edge_index + 1, total_edges)

    return finish(False)
