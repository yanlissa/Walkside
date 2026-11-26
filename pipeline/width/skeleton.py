import math
from functools import lru_cache

import cv2
import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString
from skimage.morphology import skeletonize

from pipeline.width.polygons import polygon_parts


def get_representative_line(line_geom):
    if line_geom is None or line_geom.is_empty:
        return None
    if line_geom.geom_type == 'LineString':
        return line_geom
    if line_geom.geom_type == 'MultiLineString':
        lines = list(line_geom.geoms)
        if not lines:
            return None
        return max(lines, key=lambda geom: geom.length)
    return None


def get_direction_at_distance(line, distance, delta=3.0):
    d1 = max(0, distance - delta)
    d2 = min(line.length, distance + delta)
    p1 = line.interpolate(d1)
    p2 = line.interpolate(d2)
    vx = p2.x - p1.x
    vy = p2.y - p1.y
    norm = math.hypot(vx, vy)
    if norm == 0:
        return None
    return (vx / norm, vy / norm)


def normalize_vector(vx, vy):
    norm = math.hypot(vx, vy)
    if norm == 0:
        return None
    return (vx / norm, vy / norm)


def polygon_to_local_mask(polygon, pad=5):
    if polygon is None or polygon.is_empty:
        return (None, None)
    polygon = max(polygon_parts(polygon), key=lambda p: p.area)
    minx, miny, maxx, maxy = polygon.bounds
    minx_i = int(math.floor(minx)) - pad
    miny_i = int(math.floor(miny)) - pad
    maxx_i = int(math.ceil(maxx)) + pad
    maxy_i = int(math.ceil(maxy)) + pad
    width = maxx_i - minx_i + 1
    height = maxy_i - miny_i + 1
    if width <= 0 or height <= 0:
        return (None, None)
    mask = np.zeros((height, width), dtype=np.uint8)
    exterior = np.array([[int(round(x - minx_i)), int(round(y - miny_i))] for x, y in polygon.exterior.coords], dtype=np.int32)
    cv2.fillPoly(mask, [exterior], 255)
    for interior in polygon.interiors:
        hole = np.array([[int(round(x - minx_i)), int(round(y - miny_i))] for x, y in interior.coords], dtype=np.int32)
        cv2.fillPoly(mask, [hole], 0)
    return (mask, (minx_i, miny_i))


def get_skeleton_neighbors(pixel, skeleton_pixels):
    r, c = pixel
    shifts = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    neighbors = []
    for dr, dc in shifts:
        candidate = (r + dr, c + dc)
        if candidate in skeleton_pixels:
            neighbors.append(candidate)
    return neighbors


def pixel_to_xy(pixel, offset):
    r, c = pixel
    x0, y0 = offset
    return (x0 + c, y0 + r)


def trace_skeleton_polyline_from_node(start_pixel, next_pixel, skeleton_pixels, node_pixels, visited_edges):
    path = [start_pixel, next_pixel]
    previous = start_pixel
    current = next_pixel
    visited_edges.add(frozenset([start_pixel, next_pixel]))
    while True:
        if current in node_pixels and current != start_pixel:
            break
        neighbors = get_skeleton_neighbors(current, skeleton_pixels)
        next_candidates = [item for item in neighbors if item != previous]
        if not next_candidates:
            break
        next_candidate = None
        for candidate in next_candidates:
            edge_key = frozenset([current, candidate])
            if edge_key not in visited_edges:
                next_candidate = candidate
                break
        if next_candidate is None:
            break
        visited_edges.add(frozenset([current, next_candidate]))
        previous = current
        current = next_candidate
        path.append(current)
    return path


def trace_cycle_skeleton(skeleton_pixels):
    if not skeleton_pixels:
        return []
    start = next(iter(skeleton_pixels))
    path = [start]
    previous = None
    current = start
    visited = set()
    while True:
        candidates = [item for item in get_skeleton_neighbors(current, skeleton_pixels) if item != previous]
        if not candidates:
            break
        next_pixel = None
        for candidate in candidates:
            edge_key = frozenset([current, candidate])
            if edge_key not in visited:
                next_pixel = candidate
                break
        if next_pixel is None:
            break
        visited.add(frozenset([current, next_pixel]))
        previous = current
        current = next_pixel
        if current == start:
            break
        path.append(current)
        if len(path) > len(skeleton_pixels) + 10:
            break
    return path


def build_polygon_skeleton_lines(polygon, pad=5, min_line_length=3.0):
    return list(_build_polygon_skeleton_lines(polygon, pad, min_line_length))


@lru_cache(maxsize=16)
def _build_polygon_skeleton_lines(polygon, pad, min_line_length):
    mask, offset = polygon_to_local_mask(polygon=polygon, pad=pad)
    if mask is None:
        return ()
    skeleton = skeletonize(mask > 0)
    rows, cols = np.where(skeleton)
    skeleton_pixels = set(zip(rows.tolist(), cols.tolist()))
    if not skeleton_pixels:
        return ()
    degree = {pixel: len(get_skeleton_neighbors(pixel, skeleton_pixels)) for pixel in skeleton_pixels}
    node_pixels = {pixel for pixel, deg in degree.items() if deg != 2}
    skeleton_lines = []
    visited_edges = set()
    if node_pixels:
        for node in node_pixels:
            for neighbor in get_skeleton_neighbors(node, skeleton_pixels):
                edge_key = frozenset([node, neighbor])
                if edge_key in visited_edges:
                    continue
                path = trace_skeleton_polyline_from_node(start_pixel=node, next_pixel=neighbor, skeleton_pixels=skeleton_pixels, node_pixels=node_pixels, visited_edges=visited_edges)
                if len(path) < 2:
                    continue
                coords = [pixel_to_xy(pixel, offset) for pixel in path]
                line = LineString(coords)
                if line.length >= min_line_length:
                    skeleton_lines.append(line)
    else:
        path = trace_cycle_skeleton(skeleton_pixels)
        if len(path) >= 2:
            coords = [pixel_to_xy(pixel, offset) for pixel in path]
            line = LineString(coords)
            if line.length >= min_line_length:
                skeleton_lines.append(line)
    return tuple(skeleton_lines)


def approximate_axis_lines(skeleton_lines, simplify_tolerance=8.0, min_segment_length=8.0):
    axis_segments = []
    for line in skeleton_lines:
        if line is None or line.is_empty:
            continue
        simplified = line.simplify(simplify_tolerance, preserve_topology=False)
        if simplified.geom_type != 'LineString':
            continue
        coords = list(simplified.coords)
        for p1, p2 in zip(coords[:-1], coords[1:]):
            segment = LineString([p1, p2])
            if segment.length >= min_segment_length:
                axis_segments.append(segment)
    return axis_segments


def segment_direction(segment):
    if segment is None or segment.is_empty:
        return None
    coords = list(segment.coords)
    if len(coords) < 2:
        return None
    x1, y1 = coords[0]
    x2, y2 = coords[-1]
    return normalize_vector(x2 - x1, y2 - y1)


def densify_line(line, step=10):
    line = get_representative_line(line)
    if line is None or line.is_empty or line.length == 0:
        return None
    distances = np.arange(0, line.length + 1e-06, step)
    points = shapely.line_interpolate_point(line, distances)
    coords = shapely.get_coordinates(points)
    end = shapely.line_interpolate_point(line, line.length)
    end_coords = shapely.get_coordinates(end)
    if len(end_coords):
        end_point = end_coords[0]
        if not len(coords) or not np.array_equal(coords[-1], end_point):
            coords = np.vstack((coords, end_point))
    if len(coords) < 2:
        return None
    return LineString(coords)


def split_line_to_segments(line):
    line = get_representative_line(line)
    if line is None or line.is_empty:
        return []
    coords = np.asarray(line.coords, dtype=float)
    if len(coords) < 2:
        return []
    pair_coords = np.stack((coords[:-1], coords[1:]), axis=1)
    segments = shapely.linestrings(pair_coords)
    lengths = shapely.length(segments)
    return list(segments[np.asarray(lengths) > 0])


def _prepare_axis_data(axis_segments):
    usable = []
    for segment in axis_segments:
        direction = segment_direction(segment)
        if direction is not None:
            usable.append((segment, direction))
    geometries = np.empty(len(usable), dtype=object)
    directions = np.empty((len(usable), 2), dtype=float)
    for i, (segment, direction) in enumerate(usable):
        geometries[i] = segment
        directions[i] = direction
    return geometries, directions


def evaluate_translation_against_axis(edge_line, axis_segments, dx, dy, edge_step=10, max_match_distance=120, min_parallel_cos=0.75, _axis_data=None):
    translated_edge = translate_edge_line(edge_line=edge_line, dx=dx, dy=dy)
    if translated_edge is None or translated_edge.is_empty:
        return None
    dense_edge = densify_line(line=translated_edge, step=edge_step)
    if dense_edge is None:
        return None
    edge_segments = split_line_to_segments(dense_edge)
    if not edge_segments:
        return None
    axis_geoms, axis_dirs = _prepare_axis_data(axis_segments) if _axis_data is None else _axis_data
    matches = []
    batch_rows = max(1, 65536 // max(len(axis_geoms), 1))
    for offset in range(0, len(edge_segments), batch_rows):
        group = edge_segments[offset:offset + batch_rows]
        directions = [segment_direction(segment) for segment in group]
        usable_indices = [i for i, direction in enumerate(directions) if direction is not None]
        if not usable_indices or not len(axis_geoms):
            continue
        dirs = np.asarray([directions[i] for i in usable_indices], dtype=float)
        midpoints = shapely.line_interpolate_point(np.asarray(group, dtype=object)[usable_indices], 0.5, normalized=True)
        dots = np.abs(dirs[:, 0, None] * axis_dirs[None, :, 0] + dirs[:, 1, None] * axis_dirs[None, :, 1])
        eligible = dots >= min_parallel_cos
        distances = np.full(dots.shape, np.inf, dtype=float)
        shapely.distance(midpoints[:, None], axis_geoms[None, :], out=distances, where=eligible)
        eligible &= distances <= max_match_distance
        scores = np.where(eligible, dots * 10.0 - distances / max(max_match_distance, 1), -np.inf)
        best_axis = scores.argmax(axis=1)
        valid_rows = np.flatnonzero(scores[np.arange(len(best_axis)), best_axis] > -1e18)
        axis_points = shapely.get_point(shapely.shortest_line(midpoints[valid_rows], axis_geoms[best_axis[valid_rows]]), 1)
        for row, axis_point in zip(valid_rows, axis_points):
            group_index = usable_indices[row]
            ai = int(best_axis[row])
            score = float(scores[row, ai])
            edge_segment = group[group_index]
            edge_midpoint = midpoints[row]
            axis_segment = axis_geoms[ai]
            matches.append({
                'edge_segment': edge_segment, 'axis_segment': axis_segment,
                'edge_point': edge_midpoint, 'axis_point': axis_point,
                'edge_direction': directions[group_index], 'axis_direction': tuple(axis_dirs[ai]),
                'dot': float(dots[row, ai]), 'distance': float(distances[row, ai]), 'score': score,
            })
    coverage_ratio = len(matches) / len(edge_segments)
    if not matches:
        return {'translated_edge': translated_edge, 'edge_segments': edge_segments, 'matches': [], 'coverage_ratio': coverage_ratio, 'mean_dot': 0.0, 'mean_distance': None}
    mean_dot = float(np.mean([m['dot'] for m in matches]))
    mean_distance = float(np.mean([m['distance'] for m in matches]))
    return {'translated_edge': translated_edge, 'edge_segments': edge_segments, 'matches': matches, 'coverage_ratio': float(coverage_ratio), 'mean_dot': mean_dot, 'mean_distance': mean_distance}

def _evaluate_compact_scored_translation_candidates(edge_line, axis_data, candidates, edge_step, max_match_distance, min_parallel_cos, shift_length_weight):
    if not candidates:
        return []
    edge_line = get_representative_line(edge_line)
    if edge_line is None or edge_line.is_empty:
        return [None] * len(candidates)
    coords = np.asarray(edge_line.coords, dtype=float)
    coords = np.matmul(np.eye(coords.shape[1]), coords.T).T
    offsets = np.zeros((len(candidates), coords.shape[1]), dtype=float)
    offsets[:, 0] = [candidate['dx'] for candidate in candidates]
    offsets[:, 1] = [candidate['dy'] for candidate in candidates]
    translated = shapely.linestrings(coords[None, :, :] + offsets[:, None, :])
    line_lengths = shapely.length(translated)
    usable_lines = line_lengths > 0
    distances = [np.arange(0, length + 1e-06, edge_step) if usable else np.empty(0) for length, usable in zip(line_lengths, usable_lines)]
    counts = [len(values) for values in distances]
    points = shapely.line_interpolate_point(np.repeat(translated, counts), np.concatenate(distances))
    point_coords = shapely.get_coordinates(points)
    ends = shapely.get_coordinates(shapely.line_interpolate_point(translated, line_lengths))
    starts_list = []
    ends_list = []
    segment_counts = []
    offset = 0
    for index, count in enumerate(counts):
        values = point_coords[offset:offset + count]
        offset += count
        if usable_lines[index] and (not count or not np.array_equal(values[-1], ends[index])):
            values = np.vstack((values, ends[index]))
        starts_list.append(values[:-1])
        ends_list.append(values[1:])
        segment_counts.append(max(0, len(values) - 1))
    starts = np.concatenate(starts_list)
    ends = np.concatenate(ends_list)
    candidate_ids = np.repeat(np.arange(len(candidates)), segment_counts)
    delta = ends - starts
    lengths = np.hypot(delta[:, 0], delta[:, 1])
    usable = lengths > 0
    starts = starts[usable]
    ends = ends[usable]
    delta = delta[usable]
    lengths = lengths[usable]
    candidate_ids = candidate_ids[usable]
    dirs = delta / lengths[:, None]
    midpoint_coords = (starts + ends) * 0.5
    midpoints = shapely.points(midpoint_coords)
    axis_geoms, axis_dirs = axis_data
    matched = np.zeros(len(lengths), dtype=bool)
    matched_dots = np.empty(len(lengths), dtype=float)
    matched_distances = np.empty(len(lengths), dtype=float)
    if len(axis_geoms):
        bounds = shapely.bounds(axis_geoms)
        lower_bounds = np.nextafter(bounds[:, :2] - max_match_distance, -np.inf)
        upper_bounds = np.nextafter(bounds[:, 2:] + max_match_distance, np.inf)
        batch_rows = max(1, 65536 // len(axis_geoms))
        for offset in range(0, len(lengths), batch_rows):
            group_dirs = dirs[offset:offset + batch_rows]
            dots = np.abs(group_dirs[:, 0, None] * axis_dirs[None, :, 0] + group_dirs[:, 1, None] * axis_dirs[None, :, 1])
            eligible = dots >= min_parallel_cos
            xy = midpoint_coords[offset:offset + batch_rows]
            eligible &= (xy[:, 0, None] >= lower_bounds[None, :, 0]) & (xy[:, 0, None] <= upper_bounds[None, :, 0])
            eligible &= (xy[:, 1, None] >= lower_bounds[None, :, 1]) & (xy[:, 1, None] <= upper_bounds[None, :, 1])
            distances = np.full(dots.shape, np.inf, dtype=float)
            shapely.distance(midpoints[offset:offset + batch_rows, None], axis_geoms[None, :], out=distances, where=eligible)
            eligible &= distances <= max_match_distance
            scores = np.where(eligible, dots * 10.0 - distances / max(max_match_distance, 1), -np.inf)
            best_axis = scores.argmax(axis=1)
            rows = np.arange(len(best_axis))
            valid = scores[rows, best_axis] > -1e18
            matched[offset:offset + len(valid)] = valid
            matched_dots[offset:offset + len(valid)] = dots[rows, best_axis]
            matched_distances[offset:offset + len(valid)] = distances[rows, best_axis]
    output = []
    segment_counts = np.bincount(candidate_ids, minlength=len(candidates))
    offset = 0
    for candidate, count in zip(candidates, segment_counts):
        count = int(count)
        if not count:
            output.append(None)
            continue
        valid = matched[offset:offset + count]
        matched_count = int(np.count_nonzero(valid))
        coverage_ratio = matched_count / count
        mean_dot = float(np.mean(matched_dots[offset:offset + count][valid])) if matched_count else 0.0
        mean_distance = float(np.mean(matched_distances[offset:offset + count][valid])) if matched_count else None
        mean_distance_norm = 1.0 if mean_distance is None else mean_distance / max(max_match_distance, 1)
        score = 2.0 * coverage_ratio + 0.8 * mean_dot - 0.6 * mean_distance_norm - shift_length_weight * candidate['shift_length'] - 0.1 * candidate['shift_std'] / max(edge_step, 1)
        offset += count
        output.append({**candidate, 'coverage_ratio': float(coverage_ratio), 'mean_dot': mean_dot, 'mean_distance': mean_distance, 'global_score': float(score)})
    return output

def _evaluate_scored_translation_candidate(
    edge_line, axis_segments, axis_data, candidate,
    edge_step, max_match_distance, min_parallel_cos, shift_length_weight,
):
    """One candidate; the archived evaluation and scoring formula are unchanged."""
    evaluation = evaluate_translation_against_axis(
        edge_line=edge_line, axis_segments=axis_segments,
        dx=candidate['dx'], dy=candidate['dy'], edge_step=edge_step,
        max_match_distance=max_match_distance, min_parallel_cos=min_parallel_cos,
        _axis_data=axis_data,
    )
    if evaluation is None:
        return None
    mean_distance = evaluation['mean_distance']
    if mean_distance is None:
        mean_distance_norm = 1.0
    else:
        mean_distance_norm = mean_distance / max(max_match_distance, 1)
    score = 2.0 * evaluation['coverage_ratio'] + 0.8 * evaluation['mean_dot'] - 0.6 * mean_distance_norm - shift_length_weight * candidate['shift_length'] - 0.1 * candidate['shift_std'] / max(edge_step, 1)
    return {**candidate, **evaluation, 'global_score': float(score)}


def estimate_best_global_translation_from_axis(edge_line, axis_segments, edge_step=10, max_candidate_distance=220, max_match_distance=120, min_parallel_cos=0.75, shift_cluster_radius=12, max_candidates=250, shift_length_weight=0.001, translation_pool=None, return_details=True):
    params = (edge_line, tuple(axis_segments), edge_step, max_candidate_distance, max_match_distance, min_parallel_cos, shift_cluster_radius, max_candidates, shift_length_weight)
    if translation_pool is None:
        result = _estimate_best_global_translation_from_axis(*params)
    else:
        cache = translation_pool.translation_cache
        if params not in cache:
            cache[params] = _estimate_best_global_translation_from_axis(*params, translation_pool=translation_pool)
            if len(cache) > 16:
                cache.popitem(last=False)
        else:
            cache.move_to_end(params)
        result = cache[params]
    if return_details and result is not None and 'matches' not in result:
        result = _evaluate_scored_translation_candidate(
            edge_line, params[1], _prepare_axis_data(params[1]), result,
            edge_step, max_match_distance, min_parallel_cos, shift_length_weight,
        )
        if translation_pool is not None:
            cache[params] = result
    return result


def _estimate_best_global_translation_from_axis(edge_line, axis_segments, edge_step, max_candidate_distance, max_match_distance, min_parallel_cos, shift_cluster_radius, max_candidates, shift_length_weight, translation_pool=None):
    dense_edge = densify_line(line=edge_line, step=edge_step)
    if dense_edge is None:
        return None
    coords = np.asarray(dense_edge.coords, dtype=float)
    if len(coords) < 2:
        return None
    starts = coords[:-1]
    ends = coords[1:]
    delta = ends - starts
    lengths = np.hypot(delta[:, 0], delta[:, 1])
    usable = lengths > 0
    if not np.any(usable):
        return None
    starts = starts[usable]
    ends = ends[usable]
    delta = delta[usable]
    lengths = lengths[usable]
    edge_dirs = delta / lengths[:, None]
    midpoint_coords = (starts + ends) * 0.5
    edge_midpoints = shapely.points(midpoint_coords)
    axis_data = _prepare_axis_data(axis_segments)
    axis_geoms, axis_dirs = axis_data
    if not len(axis_geoms):
        return None
    dots = np.abs(edge_dirs[:, 0, None] * axis_dirs[None, :, 0] + edge_dirs[:, 1, None] * axis_dirs[None, :, 1])
    eligible = dots >= min_parallel_cos
    distances = np.full(dots.shape, np.inf, dtype=float)
    shapely.distance(edge_midpoints[:, None], axis_geoms[None, :], out=distances, where=eligible)
    eligible &= distances <= max_candidate_distance
    pair_rows, pair_cols = np.nonzero(eligible)
    if not len(pair_rows):
        return None
    shortest = shapely.shortest_line(edge_midpoints[pair_rows], axis_geoms[pair_cols])
    axis_points = shapely.get_point(shortest, 1)
    axis_coords = shapely.get_coordinates(axis_points)
    shifts = axis_coords - midpoint_coords[pair_rows]
    pair_dots = dots[pair_rows, pair_cols]
    pair_distances = distances[pair_rows, pair_cols]
    clusters = {}
    for (dx, dy), dot, distance in zip(shifts, pair_dots, pair_distances):
        dx = float(dx)
        dy = float(dy)
        dot = float(dot)
        distance = float(distance)
        key = (int(round(dx / shift_cluster_radius)), int(round(dy / shift_cluster_radius)))
        if key not in clusters:
            clusters[key] = {'dxs': [], 'dys': [], 'dots': [], 'distances': []}
        clusters[key]['dxs'].append(dx)
        clusters[key]['dys'].append(dy)
        clusters[key]['dots'].append(dot)
        clusters[key]['distances'].append(distance)
    if not clusters:
        return None
    candidates = []
    for cluster in clusters.values():
        count = len(cluster['dxs'])
        if count == 1:
            dx = cluster['dxs'][0] + 0.0
            dy = cluster['dys'][0] + 0.0
            shift_std = 0.0
            mean_dot = cluster['dots'][0] + 0.0
            mean_distance = cluster['distances'][0] + 0.0
        else:
            dxs = np.array(cluster['dxs'], dtype=float)
            dys = np.array(cluster['dys'], dtype=float)
            if count == 2:
                dx = float((dxs[0] + dxs[1]) / 2.0)
                dy = float((dys[0] + dys[1]) / 2.0)
            else:
                dx = float(np.median(dxs))
                dy = float(np.median(dys))
            residuals = np.sqrt((dxs - dx) ** 2 + (dys - dy) ** 2)
            if count == 2:
                shift_std = float((residuals[0] + residuals[1]) / 2.0)
                mean_dot = (cluster['dots'][0] + cluster['dots'][1]) / 2.0
                mean_distance = (cluster['distances'][0] + cluster['distances'][1]) / 2.0
            else:
                shift_std = float(np.median(residuals))
                mean_dot = float(np.mean(cluster['dots']))
                mean_distance = float(np.mean(cluster['distances']))
        shift_length = float(math.hypot(dx, dy))
        seed_score = count * 2.0 + mean_dot * 5.0 - mean_distance / max(max_candidate_distance, 1) - shift_length_weight * shift_length - 0.05 * shift_std / max(edge_step, 1)
        candidates.append({'dx': dx, 'dy': dy, 'shift_length': shift_length, 'shift_std': shift_std, 'seed_score': seed_score, 'cluster_count': count})
    candidates = sorted(candidates, key=lambda item: item['seed_score'], reverse=True)[:max_candidates]
    if translation_pool is not None and translation_pool.should_parallelize(len(candidates)):
        return translation_pool.evaluate_best(
            edge_line=edge_line,
            axis_segments=axis_segments,
            axis_data=axis_data,
            candidates=candidates,
            edge_step=edge_step,
            max_match_distance=max_match_distance,
            min_parallel_cos=min_parallel_cos,
            shift_length_weight=shift_length_weight,
            return_details=False,
        )
    items = _evaluate_compact_scored_translation_candidates(
        edge_line, axis_data, candidates,
        edge_step, max_match_distance, min_parallel_cos, shift_length_weight,
    )
    best = None
    best_score = -1e+18
    for item in items:
        if item is not None and item['global_score'] > best_score:
            best_score = item['global_score']
            best = item
    return best

def translate_edge_line(edge_line, dx, dy):
    edge_line = get_representative_line(edge_line)
    if edge_line is None or edge_line.is_empty:
        return None
    return affinity.translate(edge_line, xoff=dx, yoff=dy)


def score_edge_against_polygon_axis_by_dot(edge_line, polygon, skeleton_pad=5, skeleton_min_line_length=3.0, axis_simplify_tolerance=8.0, axis_min_segment_length=8.0, edge_step=10, max_match_distance=120, min_parallel_cos=0.75, distance_sigma=120.0, translation_pool=None, fixed_shift=None):
    skeleton_lines = build_polygon_skeleton_lines(polygon=polygon, pad=skeleton_pad, min_line_length=skeleton_min_line_length)
    axis_segments = approximate_axis_lines(skeleton_lines=skeleton_lines, simplify_tolerance=axis_simplify_tolerance, min_segment_length=axis_min_segment_length)
    if not axis_segments:
        axis_segments = skeleton_lines
    if not axis_segments:
        return {'axis_status': 'no_axis_segments', 'axis_score': 0.0, 'mean_dot': 0.0, 'coverage_ratio': 0.0, 'mean_distance': None, 'shift_dx': None, 'shift_dy': None, 'shift_length': None, 'shift_std': None, 'translated_edge': None, 'skeleton_lines': skeleton_lines, 'axis_segments': axis_segments, 'edge_segments': [], 'matches': []}
    if fixed_shift is None:
        translation = estimate_best_global_translation_from_axis(edge_line=edge_line, axis_segments=axis_segments, edge_step=edge_step, max_candidate_distance=max_match_distance * 2.0, max_match_distance=max_match_distance, min_parallel_cos=min_parallel_cos, shift_cluster_radius=12, max_candidates=250, shift_length_weight=0.001, translation_pool=translation_pool)
    else:
        dx, dy = fixed_shift
        evaluation = evaluate_translation_against_axis(
            edge_line, axis_segments, dx, dy, edge_step=edge_step,
            max_match_distance=max_match_distance, min_parallel_cos=min_parallel_cos,
        )
        if evaluation is None:
            evaluation = {
                'mean_distance': None,
                'coverage_ratio': 0.0,
                'mean_dot': 0.0,
                'translated_edge': translate_edge_line(edge_line, dx, dy),
                'edge_segments': [],
                'matches': [],
            }
        translation = {
            **evaluation,
            'dx': dx,
            'dy': dy,
            'shift_length': math.hypot(dx, dy),
            'shift_std': 0.0,
            'global_score': 0.0,
            'cluster_count': 1,
        }
    if translation is None:
        dense_edge = densify_line(line=edge_line, step=edge_step)
        edge_segments = [] if dense_edge is None else split_line_to_segments(dense_edge)
        return {'axis_status': 'no_global_translation', 'axis_score': 0.0, 'mean_dot': 0.0, 'coverage_ratio': 0.0, 'mean_distance': None, 'shift_dx': None, 'shift_dy': None, 'shift_length': None, 'shift_std': None, 'translated_edge': None, 'skeleton_lines': skeleton_lines, 'axis_segments': axis_segments, 'edge_segments': edge_segments, 'matches': []}
    mean_distance = translation['mean_distance']
    if mean_distance is None:
        distance_score = 0.0
    else:
        distance_score = math.exp(-mean_distance / distance_sigma)
    shift_consistency = math.exp(-translation['shift_std'] / max(edge_step, 1))
    axis_score = (0.6 * translation['coverage_ratio'] + 0.25 * translation['mean_dot'] + 0.15 * shift_consistency) * distance_score
    return {'axis_status': 'ok_global_translation', 'axis_score': float(axis_score), 'mean_dot': translation['mean_dot'], 'coverage_ratio': float(translation['coverage_ratio']), 'mean_distance': translation['mean_distance'], 'shift_dx': translation['dx'], 'shift_dy': translation['dy'], 'shift_length': translation['shift_length'], 'shift_std': translation['shift_std'], 'translated_edge': translation['translated_edge'], 'skeleton_lines': skeleton_lines, 'axis_segments': axis_segments, 'edge_segments': translation['edge_segments'], 'matches': translation['matches'], 'global_score': translation['global_score'], 'cluster_count': translation['cluster_count']}
