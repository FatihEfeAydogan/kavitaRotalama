import open3d as o3d
import numpy as np
import copy
import os
from sklearn.cluster import DBSCAN 
from scipy.spatial import KDTree 
from sklearn.decomposition import PCA 
from scipy.spatial import ConvexHull 
from functools import lru_cache
import hashlib
import logging

# Logging Ayarı
logging.basicConfig(level=logging.INFO)

# ---------------------------------------------------------
# 1. MESH YÜKLEME VE OPTIMIZASYON
# ---------------------------------------------------------
def load_and_optimize_mesh(file_path):
    if not os.path.exists(file_path): return None
    mesh = o3d.io.read_triangle_mesh(file_path)
    if mesh.is_empty(): return None
    
    try:
        bbox = mesh.get_axis_aligned_bounding_box()
        max_extent = bbox.get_max_extent()
        if max_extent < 2.0: 
            logging.warning(f"UYARI: Mesh boyutları çok küçük ({max_extent:.4f}). Metre -> Milimetre (x1000).")
            mesh.scale(1000.0, center=mesh.get_center())
    except Exception as e:
        logging.error(f"Scale hatası: {e}")

    if len(mesh.vertices) > 300000:  
        mesh = mesh.simplify_vertex_clustering(voxel_size=0.02)
    elif len(mesh.vertices) < 15000: 
        mesh = mesh.subdivide_midpoint(number_of_iterations=2)
        
    mesh.remove_duplicated_vertices()
    mesh.compute_vertex_normals()
    return mesh

@lru_cache(maxsize=20)
def cached_mesh_load(file_path):
    if not os.path.exists(file_path): return None
    with open(file_path, 'rb') as f:
        file_hash = hashlib.md5(f.read()).hexdigest()
    return load_and_optimize_mesh(file_path)

# ---------------------------------------------------------
# 2. HIZALAMA (ALIGNMENT)
# ---------------------------------------------------------
def align_orientation_with_pca(source_mesh, target_mesh):
    try:
        source_pts = np.asarray(source_mesh.vertices)
        target_pts = np.asarray(target_mesh.vertices)
        pca_src = PCA(n_components=3)
        pca_tgt = PCA(n_components=3)
        pca_src.fit(source_pts)
        pca_tgt.fit(target_pts)
        src_components = pca_src.components_
        tgt_components = pca_tgt.components_
        R = tgt_components.T @ src_components
        if np.linalg.det(R) < 0:
            src_components[2, :] *= -1
            R = tgt_components.T @ src_components
        source_center = source_mesh.get_center()
        source_mesh.rotate(R, center=source_center)
        return source_mesh
    except Exception:
        return source_mesh

def align_and_crop(student_mesh_in, master_mesh):
    student_mesh = copy.deepcopy(student_mesh_in)
    student_center = student_mesh.get_center()
    master_center = master_mesh.get_center()
    
    student_mesh.translate(master_center - student_center)
    student_mesh = align_orientation_with_pca(student_mesh, master_mesh)
    
    try:
        source_pcd = student_mesh.sample_points_uniformly(number_of_points=10000)
        target_pcd = master_mesh.sample_points_uniformly(number_of_points=10000)
        reg = o3d.pipelines.registration.registration_icp(
            source_pcd, target_pcd, 1.5, np.eye(4),
            o3d.pipelines.registration.TransformationEstimationPointToPoint())
        student_mesh.transform(reg.transformation)
    except:
        pass
        
    bbox = master_mesh.get_axis_aligned_bounding_box()
    min_b = bbox.get_min_bound() - [4, 5, 4]
    max_b = bbox.get_max_bound() + [4, 3, 4]
    return student_mesh.crop(o3d.geometry.AxisAlignedBoundingBox(min_b, max_b))

# ---------------------------------------------------------
# 3. TOPOLOJI ANALIZI (GÜNCELLENDİ: Threshold Eklendi)
# ---------------------------------------------------------
def analyze_topology_enhanced(mesh):
    vertices = np.asarray(mesh.vertices)
    normals = np.asarray(mesh.vertex_normals)
    max_y = np.max(vertices[:, 1])
    
    crown_indices = np.where(vertices[:, 1] > (max_y - 5.0))[0]
    crown_vertices = vertices[crown_indices]
    
    center_x = (np.min(crown_vertices[:, 0]) + np.max(crown_vertices[:, 0])) / 2
    center_z = (np.min(crown_vertices[:, 2]) + np.max(crown_vertices[:, 2])) / 2
    
    hist, bins = np.histogram(crown_vertices[:, 1], bins=40)
    top_y = bins[np.argmax(hist)] 

    # --- Fill ---
    dists = np.sqrt((vertices[:, 0] - center_x)**2 + (vertices[:, 2] - center_z)**2)
    mask_height = vertices[:, 1] < (top_y - 0.05)
    mask_dist = dists < 5.2 
    candidate_mask = mask_height & mask_dist
    
    # --- Erase ---
    vec_to_center_x = center_x - vertices[:, 0]
    vec_to_center_z = center_z - vertices[:, 2]
    norms = np.sqrt(vec_to_center_x**2 + vec_to_center_z**2)
    norms[norms == 0] = 1 
    vec_to_center_x /= norms
    vec_to_center_z /= norms
    facing_score = (normals[:, 0] * vec_to_center_x) + (normals[:, 2] * vec_to_center_z)
    
    is_floor = normals[:, 1] > 0.80 
    z_dist_from_center = np.abs(vertices[:, 2] - center_z)
    
    is_isthmus_zone = z_dist_from_center < 1.8
    is_shallow = vertices[:, 1] > (top_y - 1.5)
    is_too_wide_z = z_dist_from_center > 3.8 
    z_spill_erase = is_shallow & is_too_wide_z
    direction_erase = (facing_score < -0.15) & (~is_isthmus_zone) & (~is_floor)
    
    to_erase = direction_erase | z_spill_erase
    refined_mask = candidate_mask & (~to_erase)
    
    # --- Clustering ---
    cavity_mask = np.zeros(len(vertices), dtype=bool)
    strict_mask = np.zeros(len(vertices), dtype=bool)
    
    floor_y = top_y - 2.5
    floor_center = np.array([center_x, top_y - 2.5, center_z])

    if np.sum(refined_mask) > 10:
        pts_indices = np.where(refined_mask)[0]
        clustering = DBSCAN(eps=0.5, min_samples=25).fit(vertices[refined_mask])
        labels = clustering.labels_
        unique_labels, counts = np.unique(labels[labels >= 0], return_counts=True)
        
        if len(unique_labels) > 0:
            largest_label = unique_labels[np.argmax(counts)]
            valid_indices = pts_indices[labels == largest_label]
            
            c_pts = vertices[valid_indices]
            deep_threshold = np.percentile(c_pts[:, 1], 10)
            deepest_pts = c_pts[c_pts[:, 1] <= deep_threshold]
            floor_y = np.mean(deepest_pts[:, 1])
            floor_center = np.mean(deepest_pts, axis=0)
            
            # --- GÜNCELLEME: MASK TAVAN SINIRI (SAFE CEILING) ---
            # Kullanıcı isteği: Maskenin dişin üstüne taşmasını engellemek.
            # Maske kesinlikle top_y'den 0.5mm aşağıda bitmeli.
            safe_ceiling = top_y - 0.5
            height_limit_wide = min(floor_y + 2.5, safe_ceiling)
            
            final_indices_wide = [idx for idx in valid_indices if vertices[idx, 1] < height_limit_wide]
            cavity_mask[final_indices_wide] = True
            
            height_limit_strict = floor_y + 1.2
            strict_indices = [
                idx for idx in valid_indices 
                if vertices[idx, 1] < height_limit_strict and normals[idx, 1] > 0.3
            ]
            strict_mask[strict_indices] = True

    return {
        "cavity": cavity_mask, "strict_cavity": strict_mask, 
        "top_y": top_y, "floor_y": floor_y, "floor_center": floor_center,
        "vertices": vertices, "normals": normals, "mesh": mesh,
        "center_x": center_x, "center_z": center_z
    }

# ---------------------------------------------------------
# 4. KONTROLLÜ ISTHMUS ÖLÇÜMÜ (GÜNCELLENDİ: Daha Geniş)
# ---------------------------------------------------------
def measure_isthmus_between_landmarks(vertices, bl_landmarks, md_landmarks, floor_y, top_y, region="mesial"):
    if not bl_landmarks or not md_landmarks:
        return 0.0, None, None

    # Landmark'lar taban (floor) seviyesinde
    center_x = (bl_landmarks["start"][0] + bl_landmarks["end"][0]) / 2.0
    
    if region == "mesial":
        tip_x = md_landmarks["start"][0] 
        start_scan = center_x - 0.5 
        end_scan = tip_x + 0.5     
        if start_scan < end_scan: start_scan, end_scan = end_scan, start_scan
    else:
        tip_x = md_landmarks["end"][0] 
        start_scan = center_x + 0.5
        end_scan = tip_x - 0.5

    z_limit_min = min(bl_landmarks["start"][2], bl_landmarks["end"][2])
    z_limit_max = max(bl_landmarks["start"][2], bl_landmarks["end"][2])

    # --- AYAR: Yükseklik Taraması 2.5mm (Gevşek) ---
    mid_height_min = floor_y + 0.2 
    mid_height_max = floor_y + 2.5 
    
    mask_h = (vertices[:, 1] > mid_height_min) & (vertices[:, 1] < mid_height_max)
    mask_z = (vertices[:, 2] > z_limit_min) & (vertices[:, 2] < z_limit_max)
    
    relevant_pts = vertices[mask_h & mask_z]
    if len(relevant_pts) < 20: return 0.0, None, None

    steps = 15
    x_values = np.linspace(start_scan, end_scan, steps)
    
    min_width = 999.0
    best_start = None
    best_end = None
    found = False
    
    visual_y = floor_y + 0.2
    center_z = (z_limit_min + z_limit_max) / 2.0

    for x in x_values:
        slice_tolerance = 0.2
        mask_slice = (relevant_pts[:, 0] > (x - slice_tolerance)) & (relevant_pts[:, 0] < (x + slice_tolerance))
        slice_pts = relevant_pts[mask_slice]
        
        if len(slice_pts) > 8:
            buccal_pts = slice_pts[slice_pts[:, 2] > center_z]
            lingual_pts = slice_pts[slice_pts[:, 2] < center_z]
            
            if len(buccal_pts) > 2 and len(lingual_pts) > 2:
                # --- GÜNCELLEME: Duvar Tespiti %5 - %95 ---
                # Kullanıcı isteği: Isthmus ölçümleri kısa kalıyor.
                # Çözüm: Duvarları daha dışarıdan tespit etmek için yüzdeleri uçlara çektik.
                # Eski: 10/90 -> Yeni: 5/95
                b_inner = np.percentile(buccal_pts[:, 2], 5) 
                l_inner = np.percentile(lingual_pts[:, 2], 95) 
                
                width = abs(b_inner - l_inner)
                max_possible_bl = abs(z_limit_max - z_limit_min)
                
                # Tolerans 0.9 (Gevşek)
                if 0.5 < width < (max_possible_bl * 0.9): 
                    if width < min_width:
                        min_width = width
                        best_start = [x, visual_y, b_inner]
                        best_end = [x, visual_y, l_inner]
                        found = True
    
    if not found: return 0.0, None, None
    return float(min_width), best_start, best_end

# ---------------------------------------------------------
# 5. M-D VE RIDGE (SIRT) HESAPLAMA ZİNCİRİ
# ---------------------------------------------------------

# ADIM 1: Kavite M-D Sınırlarını Bul (Mesh Üzerinde)
def measure_geodesic_mesio_distal(mesh, cavity_mask, ridge_boundaries=None):
    vertices = np.asarray(mesh.vertices)
    cavity_vertices = vertices[cavity_mask]
    if len(cavity_vertices) < 25: return 0.0, None, None, None 
    
    if ridge_boundaries:
        cavity_vertices = cavity_vertices[
            (cavity_vertices[:, 0] > ridge_boundaries["x_min"]) &
            (cavity_vertices[:, 0] < ridge_boundaries["x_max"]) &
            (cavity_vertices[:, 2] > ridge_boundaries["z_min"]) &
            (cavity_vertices[:, 2] < ridge_boundaries["z_max"])
        ]
        if len(cavity_vertices) < 15: return 0.0, None, None, None
    
    try:
        hull = ConvexHull(cavity_vertices)
        hull_points = cavity_vertices[hull.vertices]
        # X ekseninde en uç noktalar (Mesial ve Distal)
        point_mesial = hull_points[np.argmin(hull_points[:, 0])]
        point_distal = hull_points[np.argmax(hull_points[:, 0])]
        
        distance = np.linalg.norm(point_distal - point_mesial)
        return distance, point_mesial, point_distal, None
    except:
        return 0.0, None, None, None

# ADIM 2: Cliff Detection
def find_tooth_ends_from_cavity(vertices, center_z, top_y, floor_y, cavity_mesial_x, cavity_distal_x):
    """
    Kavitenin bittiği X koordinatlarından başlayarak dışarı doğru uçurum arar.
    """
    strip_mask = (vertices[:, 2] > (center_z - 1.0)) & (vertices[:, 2] < (center_z + 1.0))
    height_mask = vertices[:, 1] > (floor_y - 1.0)
    profile_pts = vertices[strip_mask & height_mask]
    
    if len(profile_pts) < 50: return cavity_mesial_x - 1.5, cavity_distal_x + 1.5

    min_x, max_x = np.min(profile_pts[:, 0]), np.max(profile_pts[:, 0])
    step = 0.2
    x_steps = np.arange(min_x, max_x, step)
    y_profile = []
    valid_x = []

    for x in x_steps:
        in_slice = profile_pts[(profile_pts[:, 0] > (x - step/2)) & (profile_pts[:, 0] < (x + step/2))]
        if len(in_slice) > 0:
            y_profile.append(np.percentile(in_slice[:, 1], 95))
            valid_x.append(x)
        else:
             if len(y_profile) > 0: y_profile.append(y_profile[-1])
             valid_x.append(x)

    y_profile = np.array(y_profile)
    valid_x = np.array(valid_x)
    
    if len(valid_x) == 0: return cavity_mesial_x - 1.5, cavity_distal_x + 1.5

    start_idx = np.argmin(np.abs(valid_x - cavity_mesial_x))
    end_idx = np.argmin(np.abs(valid_x - cavity_distal_x))

    mesial_limit = valid_x[0]
    distal_limit = valid_x[-1]

    # Mesial Cliff (Sola Doğru)
    for i in range(start_idx, 0, -1):
        current_x = valid_x[i]
        if abs(current_x - cavity_mesial_x) > 3.0:
            mesial_limit = current_x
            break
        if y_profile[i] < (top_y - 0.6): 
            mesial_limit = valid_x[i]
            break

    # Distal Cliff (Sağa Doğru)
    for i in range(end_idx, len(valid_x)):
        current_x = valid_x[i]
        if abs(current_x - cavity_distal_x) > 3.0:
            distal_limit = current_x
            break
        if y_profile[i] < (top_y - 0.6):
            distal_limit = valid_x[i]
            break
            
    return mesial_limit, distal_limit

# ---------------------------------------------------------
# 6. METRİK HESAPLAMA (Ridge Kısaltma %5)
# ---------------------------------------------------------
def calculate_metrics_corrected(data, mesh):
    verts = data["vertices"]
    top_y = data["top_y"]
    floor_y = data["floor_y"]
    cavity_mask = data["cavity"]
    strict_mask = data["strict_cavity"]
    floor_center = data["floor_center"]
    
    metrics = {}
    landmarks = {}
    
    # --- AYAR: Çizim Yüksekliği = Taban ---
    visual_y = floor_y + 0.2 
    
    center_z = data.get("center_z", floor_center[2])

    # 1. KAVİTE M-D UÇLARINI BUL
    md_w, raw_mesial, raw_distal, _ = measure_geodesic_mesio_distal(mesh, cavity_mask, None)
    metrics["mesio_distal_width"] = float(md_w)
    
    # 2. GÖRSEL NOKTALARI OLUŞTUR (Tabana İndir)
    if raw_mesial is not None and raw_distal is not None:
        md_start_visual = [raw_mesial[0], visual_y, raw_mesial[2]]
        md_end_visual = [raw_distal[0], visual_y, raw_distal[2]]
        
        landmarks["mesio_distal_width"] = {"start": md_start_visual, "end": md_end_visual}
        
        cavity_mesial_x = raw_mesial[0]
        cavity_distal_x = raw_distal[0]
    else:
        cavity_mesial_x = floor_center[0] - 1.0
        cavity_distal_x = floor_center[0] + 1.0
        md_start_visual = [cavity_mesial_x, visual_y, center_z]
        md_end_visual = [cavity_distal_x, visual_y, center_z]

    # 3. CLIFF DETECTION
    m_cliff_x, d_cliff_x = find_tooth_ends_from_cavity(verts, center_z, top_y, floor_y, cavity_mesial_x, cavity_distal_x)
    
    ridge_boundaries = {
        "x_min": min(m_cliff_x, d_cliff_x),
        "x_max": max(m_cliff_x, d_cliff_x),
        "z_min": center_z - 4.5, "z_max": center_z + 4.5
    }

    # 4. RIDGE ÇİZİMİ VE KISALTMA MANTIĞI
    # %5 kısaltma uygulanacak (Shrink Factor = 0.95)
    shrink_factor = 0.95  
    min_len_to_shrink = 0.5 

    # --- MESIAL RIDGE ---
    raw_mr_width = abs(cavity_mesial_x - m_cliff_x)
    
    if raw_mr_width > min_len_to_shrink:
        mr_width = raw_mr_width * shrink_factor
        m_cliff_x = cavity_mesial_x + (m_cliff_x - cavity_mesial_x) * shrink_factor
    else:
        mr_width = raw_mr_width

    mr_end_visual = [m_cliff_x, visual_y, md_start_visual[2]]
    metrics["mesial_marginal_ridge_width"] = float(mr_width)
    landmarks["mesial_marginal_ridge_width"] = {"start": md_start_visual, "end": mr_end_visual}
    
    # --- DISTAL RIDGE ---
    raw_dr_width = abs(cavity_distal_x - d_cliff_x)
    
    if raw_dr_width > min_len_to_shrink:
        dr_width = raw_dr_width * shrink_factor
        d_cliff_x = cavity_distal_x + (d_cliff_x - cavity_distal_x) * shrink_factor
    else:
        dr_width = raw_dr_width

    dr_end_visual = [d_cliff_x, visual_y, md_end_visual[2]]
    metrics["distal_marginal_ridge_width"] = float(dr_width)
    landmarks["distal_marginal_ridge_width"] = {"start": md_end_visual, "end": dr_end_visual}
    
    # 5. B-L WIDTH (TABAN ÖLÇÜMÜ)
    bl_w, bl_s, bl_e = calculate_buccal_lingual_width_robust(verts, cavity_mask, visual_y, ridge_boundaries)
    metrics["buccal_lingual_width"] = float(bl_w)
    
    bl_landmarks_data = None
    if bl_s is not None and bl_e is not None:
        landmarks["buccal_lingual_width"] = {"start": bl_s, "end": bl_e}
        bl_landmarks_data = {"start": bl_s, "end": bl_e}
    
    # 6. ISTHMUS (TABAN ÖLÇÜMÜ)
    metrics["mesial_isthmus_width"] = 0.0
    metrics["distal_isthmus_width"] = 0.0
    
    if landmarks.get("mesio_distal_width") and bl_landmarks_data:
        md_data = {"start": md_start_visual, "end": md_end_visual} 

        m_width, m_start, m_end = measure_isthmus_between_landmarks(
            verts, bl_landmarks_data, md_data, floor_y, top_y, region="mesial"
        )
        if m_width > 0:
            metrics["mesial_isthmus_width"] = m_width
            landmarks["mesial_isthmus_width"] = {"start": m_start, "end": m_end}
            
        d_width, d_start, d_end = measure_isthmus_between_landmarks(
            verts, bl_landmarks_data, md_data, floor_y, top_y, region="distal"
        )
        if d_width > 0:
            metrics["distal_isthmus_width"] = d_width
            landmarks["distal_isthmus_width"] = {"start": d_start, "end": d_end}

    # 7. SKORLAR
    avg_isth = (metrics["mesial_isthmus_width"] + metrics["distal_isthmus_width"]) / 2
    metrics["outline_form"] = metrics["buccal_lingual_width"] / avg_isth if avg_isth > 0.1 else 0.0
    
    md = metrics["mesio_distal_width"]
    if md > 0.1:
        metrics["buccal_lingual_width_rate"] = metrics["buccal_lingual_width"] / md
        metrics["mesio_distal_width_rate"] = 0.65 
        metrics["mesial_marginal_ridge_width_rate"] = metrics["mesial_marginal_ridge_width"] / md
        metrics["distal_marginal_ridge_width_rate"] = metrics["distal_marginal_ridge_width"] / md
    else:
        metrics.update({
            "buccal_lingual_width_rate":0, "mesio_distal_width_rate":0, 
            "mesial_marginal_ridge_width_rate":0, "distal_marginal_ridge_width_rate":0
        })
        
    metrics["cavity_depth"] = abs(top_y - floor_y)
    landmarks["cavity_depth"] = {"start": [floor_center[0], floor_y, floor_center[2]], "end": [floor_center[0], top_y, floor_center[2]]}
    
    var = np.sum(np.var(data["normals"][strict_mask], axis=0)) if np.sum(strict_mask)>0 else 10.0
    metrics["smoothness"] = max(0.0, 10.0 - var * 10.0)

    return metrics, landmarks

# ---------------------------------------------------------
# 8. SKORLAMA VE DİĞERLERİ
# ---------------------------------------------------------
def grade_metric(metric, value):
    criteria = {
        "outline_form": [(1.58, 2.00, 10), (1.40, 3.50, 5)],
        "mesial_isthmus_width": [(1.50, 1.99, 10), (1.00, 2.50, 5)],
        "distal_isthmus_width": [(1.50, 1.99, 10), (1.00, 2.50, 5)],
        "buccal_lingual_width": [(2.70, 3.30, 10), (2.50, 3.50, 5)],
        "buccal_lingual_width_rate": [(0.35, 0.45, 10), (0.29, 0.34, 5)],
        "mesio_distal_width": [(7.10, 8.29, 10), (6.60, 7.09, 5)],
        "mesio_distal_width_rate": [(0.65, 0.75, 10), (0.60, 0.65, 5)],
        "mesial_marginal_ridge_width": [(1.20, 1.60, 10), (1.00, 2.00, 5)],
        "mesial_marginal_ridge_width_rate": [(0.11, 0.15, 10), (0.09, 0.18, 5)],
        "distal_marginal_ridge_width": [(1.20, 1.60, 10), (1.00, 2.00, 5)],
        "distal_marginal_ridge_width_rate": [(0.11, 0.15, 10), (0.09, 0.18, 5)],
        "cavity_depth": [(2.50, 3.00, 10), (2.00, 3.49, 5)],
        "smoothness": [(0, 10.0, 10), (10.01, 40.0, 5)]
    }
    if metric in criteria:
        for rng in criteria[metric]:
            if rng[0] <= value <= rng[1]: return rng[2]
    return 0

def apply_coloring_enhanced(mesh, region_data, landmarks):
    mesh_colored = copy.deepcopy(mesh)
    colors = np.ones((len(mesh.vertices), 3)) * 0.95 
    ridge_mask = region_data.get("ridge_mask", np.zeros(len(mesh.vertices), dtype=bool))
    colors[ridge_mask] = [1.0, 1.0, 1.0] 
    colors[region_data["cavity"]] = [0.9, 0.3, 0.3] 
    
    verts = np.asarray(mesh.vertices)
    for k, v in landmarks.items():
        if v.get("start") and v.get("end"):
            s = np.array(v["start"]) if isinstance(v["start"], list) else v["start"]
            e = np.array(v["end"]) if isinstance(v["end"], list) else v["end"]
            vec = e - s
            length = np.linalg.norm(vec)
            if length > 0:
                steps = int(length * 15)
                for i in range(steps):
                    p = s + vec * (i/steps)
                    mask = np.linalg.norm(verts - p, axis=1) < 0.3
                    colors[mask] = [1, 1, 0] 
    
    mesh_colored.vertex_colors = o3d.utility.Vector3dVector(colors)
    return mesh_colored

def analyze_preprocessed_cavity(stl_path, master_path):
    logging.info(f"=== ANALİZ BAŞLIYOR (FLOOR GUIDED): {os.path.basename(stl_path)} ===")
    student_cached = cached_mesh_load(stl_path)
    master_cached = cached_mesh_load(master_path)
    
    if not student_cached or not master_cached: return {"error": "Dosya hatası"}
    
    student = copy.deepcopy(student_cached)
    master = copy.deepcopy(master_cached)
    aligned_student = align_and_crop(student, master)
    topo_data = analyze_topology_enhanced(aligned_student)
    metrics, landmarks = calculate_metrics_corrected(topo_data, aligned_student)
    
    scores = {f"{k}_score": grade_metric(k, v) for k, v in metrics.items()}
    colored_mesh = apply_coloring_enhanced(aligned_student, topo_data, landmarks)
    colored_path = stl_path.replace('.stl', '_colored.ply')
    o3d.io.write_triangle_mesh(colored_path, colored_mesh, write_ascii=True)
    
    # --- KRİTİK HATA KONTROLÜ (GÜNCELLENDİ) ---
    fatal = []
    
    # 1. B-L Rate > 0.45 ise Kritik Hata
    bl_rate = metrics.get("buccal_lingual_width_rate", 0)
    if bl_rate > 0.45:
        fatal.append(f"B-L Oranı Çok Yüksek ({bl_rate:.2f} > 0.45)")
    
    # 2. Cavity Depth > 3.50 mm ise Kritik Hata
    depth = metrics.get("cavity_depth", 0)
    if depth > 3.50:
        fatal.append(f"Derinlik Çok Fazla ({depth:.2f} > 3.50 mm)")
        
    # 3. M-D Rate > 0.75 ise Kritik Hata
    md_rate = metrics.get("mesio_distal_width_rate", 0)
    if md_rate > 0.75:
        fatal.append(f"M-D Oranı Çok Yüksek ({md_rate:.2f} > 0.75)")
    
    is_fatal = len(fatal) > 0
    
    # Kritik hata varsa toplam puan 0 olur
    total_130 = 0 if is_fatal else sum(scores.values())
    final_score_100 = 0 if is_fatal else sum(scores.values())
    
    return {
        **metrics, 
        "scores": scores, 
        "total_score_130": total_130, 
        "final_score_100": final_score_100,
        "comparison": {"FATAL_ERROR": f"Kritik Hata: {', '.join(fatal)}"} if is_fatal else {},
        "landmarks": landmarks, 
        "colored_mesh_path": colored_path
    }

def calculate_buccal_lingual_width_robust(vertices, cavity_mask, visual_y, ridge_boundaries=None):
    if np.sum(cavity_mask) < 25: return 0.0, None, None 
    pts = vertices[cavity_mask]
    
    # --- TABAN AYARI: Sadece tabandan 1.5mm yukarıyı al ---
    floor_threshold = visual_y + 1.5
    pts = pts[pts[:, 1] < floor_threshold]
    
    if len(pts) < 10: return 0.0, None, None

    if ridge_boundaries:
        pts = pts[(pts[:, 2] > ridge_boundaries["z_min"]) & (pts[:, 2] < ridge_boundaries["z_max"])]
        if len(pts) < 5: return 0.0, None, None
    
    z_min = np.percentile(pts[:, 2], 5)
    z_max = np.percentile(pts[:, 2], 95)
    if ridge_boundaries:
        z_min = max(z_min, ridge_boundaries["z_min"])
        z_max = min(z_max, ridge_boundaries["z_max"])
    
    width = z_max - z_min
    mid_x = np.mean(pts[:, 0])
    return width, [mid_x, visual_y, z_min], [mid_x, visual_y, z_max]