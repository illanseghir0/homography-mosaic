"""Homography estimation, image rectification, projection and mosaicking (TS225 project, ENSEIRB-MATMECA).

Only numpy is needed. Images are numpy arrays (H x W or H x W x C); points are (x, y) pixel coordinates.
"""
import numpy as np


def homography_estimate (x1, y1, x2, y2):
    
    n = len(x1)
    
    A = []
    B = []
    
    for i in range(n):
        A.append([x1[i], y1[i], 1, 0, 0, 0, -x1[i]*x2[i], -y1[i]*x2[i]])
        B.append([x2[i]])
        A.append([0, 0, 0, x1[i], y1[i], 1, -x1[i]*y2[i], -y1[i]*y2[i]])
        B.append([y2[i]])
        
    A = np.array(A)
    B = np.array(B)
    
    X = np.linalg.inv(A.T @ A) @ A.T @ B  
    X = X.flatten()
    
    H = np.array([
        [X[0], X[1], X[2]],
        [X[3], X[4], X[5]],
        [X[6], X[7], 1.0]])
    
    return H 


def homography_apply (H, x1, y1):
    
    n = len (x1)
    x2 = []
    y2 = []
    
    for i in range(n) :
         x2.append((H[0,0]*x1[i] + H[0,1]*y1[i] + H[0,2]) /
                   (H[2,0]*x1[i] + H[2,1]*y1[i] + H[2,2]))
         
         y2.append((H[1,0]*x1[i] + H[1,1]*y1[i] + H[1,2]) /
                   (H[2,0]*x1[i] + H[2,1]*y1[i] + H[2,2]))
         
    return x2,y2

def homography_extraction(I1, x, y, w, h):
    
    x_dst = np.array([0, w-1, w-1, 0])
    y_dst = np.array([0, 0, h-1, h-1])
    
    # Homographie destination -> source
    H = homography_estimate(x_dst, y_dst, x, y)
    
    # Image destination vide
    if I1.ndim == 3:  # couleur
        I2 = np.zeros((h, w, I1.shape[2]), dtype=I1.dtype)
    else:             # niveaux de gris
        I2 = np.zeros((h, w), dtype=I1.dtype)
    
    # Coordonnées de tous les pixels de destination
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    xx_flat = xx.flatten()
    yy_flat = yy.flatten()
    
    # Appliquer l'homographie pour chaque pixel
    x_src, y_src = homography_apply(H, xx_flat, yy_flat)
    
    x_src = np.array(x_src) 
    y_src = np.array(y_src)
    
    # Interpolation du plus proche voisin 
    x_src = np.round(np.array(x_src)).astype(int)
    y_src = np.round(np.array(y_src)).astype(int)

    # Copier les valeurs depuis l'image source
    if I1.ndim == 3:  # couleur
        for c in range(I1.shape[2]):
            I2[yy_flat, xx_flat, c] = I1[y_src, x_src, c]
    else:             # niveaux de gris
        I2[yy_flat, xx_flat] = I1[y_src, x_src]
    

    return I2


def homography_projection(I1, I2, x, y):
    
    h1, w1 = I1.shape[:2]

    x_src = np.array([0, w1-1, w1-1, 0])
    y_src = np.array([0, 0, h1-1, h1-1])

    # Homographie source -> destination
    H = homography_estimate(x, y, x_src, y_src)

    # Taille destination
    h2, w2 = I2.shape[:2]

    xx, yy = np.meshgrid(np.arange(w2), np.arange(h2))
    xx_flat = xx.flatten()
    yy_flat = yy.flatten()

    x_s, y_s = homography_apply(H, xx_flat, yy_flat)

    x_s = np.round(np.array(x_s)).astype(int)
    y_s = np.round(np.array(y_s)).astype(int)

    # Masque pour ne prendre que les pixels valides
    mask = (x_s >= 0) & (x_s < w1) & (y_s >= 0) & (y_s < h1)

    I2_mod = I2.copy()
    if I1.ndim == 3:
        for c in range(I1.shape[2]):
            I2_mod[yy_flat[mask], xx_flat[mask], c] = I1[y_s[mask], x_s[mask], c]
    else:
        I2_mod[yy_flat[mask], xx_flat[mask]] = I1[y_s[mask], x_s[mask]]

    return I2_mod


# Echange direct des 2 contenus
def homography_cross_projection(I, x1, y1, x2, y2):

    # Taille des deux zones à extraire
    w1 = int(np.ceil(np.max(x1) - np.min(x1)))
    h1 = int(np.ceil(np.max(y1) - np.min(y1)))
    w2 = int(np.ceil(np.max(x2) - np.min(x2)))
    h2 = int(np.ceil(np.max(y2) - np.min(y2)))

    # éviter tailles nulles
    w1 = max(2, w1); h1 = max(2, h1)
    w2 = max(2, w2); h2 = max(2, h2)

    
    patch1 = homography_extraction(I, x1, y1, w1, h1)
    patch2 = homography_extraction(I, x2, y2, w2, h2)

    
    I_out = I.copy()
    I_out = homography_projection(patch1, I_out, x2, y2)
    I_out = homography_projection(patch2, I_out, x1, y1)

    return I_out


# Echange en passant par un carré intermédiaire
def homography_cross_projection_carre(I, x1, y1, x2, y2):
    
    # Carré virtuel [-1, 1]
    xc = np.array([-1,  1,  1, -1])
    yc = np.array([ 1,  1, -1, -1])
    
    # Homographies : quad -> carré -> quad
    H_1_to_C = homography_estimate(x1, y1, xc, yc)
    H_2_to_C = homography_estimate(x2, y2, xc, yc)
    H_C_to_1 = homography_estimate(xc, yc, x1, y1)
    H_C_to_2 = homography_estimate(xc, yc, x2, y2)
    
    # Composition : quad1 -> carré -> quad2 et inverse
    H_1_to_2 = H_C_to_2 @ H_1_to_C
    H_2_to_1 = H_C_to_1 @ H_2_to_C
    
    h, w = I.shape[:2]
    I_out = I.copy()
    
    # Pixels du quad2
    xx2, yy2 = np.meshgrid(np.arange(min(x2), max(x2)+1), np.arange(min(y2), max(y2)+1))
    xs_2to1, ys_2to1 = homography_apply(H_2_to_1, xx2, yy2)
    xs_2to1 = np.round(np.array(xs_2to1)).astype(int)
    ys_2to1 = np.round(np.array(ys_2to1)).astype(int)
    
    # Pixels du quad1
    xx1, yy1 = np.meshgrid(np.arange(min(x1), max(x1)+1), np.arange(min(y1), max(y1)+1))
    xs_1to2, ys_1to2 = homography_apply(H_1_to_2, xx1, yy1)
    xs_1to2 = np.round(np.array(xs_1to2)).astype(int)
    ys_1to2 = np.round(np.array(ys_1to2)).astype(int)
    
    # Appliquer
    if I.ndim == 3:
        for c in range(I.shape[2]):
            I_out[yy2, xx2, c] = I[ys_2to1, xs_2to1, c]
            I_out[yy1, xx1, c] = I[ys_1to2, xs_1to2, c]
    else:
        I_out[yy2, xx2] = I[ys_2to1, xs_2to1]
        I_out[yy1, xx1] = I[ys_1to2, xs_1to2]
    
    return I_out


# Structure MIB : dictionnaire avec 'I' (image), 'M' (masque), 'B' (boîte englobante)
# B = (x_min, y_min, x_max, y_max) dans le repère commun

def i_to_mib(I):

    h, w = I.shape[:2]
    
    mib = {
        'I': I.astype(np.float64),
        'M': np.ones((h, w), dtype=np.float64),  # Tous les pixels sont valides
        'B': (0, 0, w - 1, h - 1)  # Boîte englobante initiale
    }
    
    return mib


def mib_transform(mib, H):
    """
    Applique une homographie H à une structure MIB.
    """
    I = mib['I']
    M = mib['M']
    B = mib['B']  
    h, w = I.shape[:2]
    
    # Coins dans le repère global (boîte englobante initiale)
    x_min_in, y_min_in, x_max_in, y_max_in = B
    coins_x = np.array([x_min_in, x_max_in, x_max_in, x_min_in])
    coins_y = np.array([y_min_in, y_min_in, y_max_in, y_max_in])
    
    # Transformer les coins
    coins_x_trans, coins_y_trans = homography_apply(H, coins_x, coins_y)
    coins_x_trans = np.array(coins_x_trans)
    coins_y_trans = np.array(coins_y_trans)
    
    # Nouvelle boîte englobante
    x_min_out = int(np.floor(np.min(coins_x_trans)))
    x_max_out = int(np.ceil(np.max(coins_x_trans)))
    y_min_out = int(np.floor(np.min(coins_y_trans)))
    y_max_out = int(np.ceil(np.max(coins_y_trans)))
    
    new_w = x_max_out - x_min_out + 1
    new_h = y_max_out - y_min_out + 1
    
    # Création des nouvelles images et masque
    if I.ndim == 3:
        I_out = np.zeros((new_h, new_w, I.shape[2]), dtype=np.float64)
    else:
        I_out = np.zeros((new_h, new_w), dtype=np.float64)
    
    M_out = np.zeros((new_h, new_w), dtype=np.float64)
    
    # Homographie inverse
    H_inv = np.linalg.inv(H)
    
    # Coordonnées de sortie dans le repère global
    xx, yy = np.meshgrid(np.arange(new_w), np.arange(new_h))
    xx_global = xx + x_min_out
    yy_global = yy + y_min_out
    
    # Trouver pixels source
    x_src_global, y_src_global = homography_apply(H_inv, xx_global.flatten(), yy_global.flatten())
    x_src_global = np.array(x_src_global).reshape(new_h, new_w)
    y_src_global = np.array(y_src_global).reshape(new_h, new_w)
    
    # Convertir en coordonnées locales 
    x_src_local = x_src_global - x_min_in
    y_src_local = y_src_global - y_min_in
    
    # Arrondir
    x_src_int = np.round(x_src_local).astype(int)
    y_src_int = np.round(y_src_local).astype(int)
    
    # Masque des pixels valides
    valid = (x_src_int >= 0) & (x_src_int < w) & (y_src_int >= 0) & (y_src_int < h)
    
    # Copier les pixels valides
    if I.ndim == 3:
        for c in range(I.shape[2]):
            I_out[valid, c] = I[y_src_int[valid], x_src_int[valid], c]
    else:
        I_out[valid] = I[y_src_int[valid], x_src_int[valid]]
    
    M_out[valid] = M[y_src_int[valid], x_src_int[valid]]
    M_out = (M_out > 0).astype(np.float64)
    
    mib_out = {
        'I': I_out,
        'M': M_out,
        'B': (x_min_out, y_min_out, x_max_out, y_max_out)
    }
    
    return mib_out


def mib_fusion(mib1, mib2):
    """
    Fusionne deux MIB : moyenne pondérée par les masques.
    """
    # Calcul de la boîte englobante commune
    x_min = min(mib1['B'][0], mib2['B'][0])
    y_min = min(mib1['B'][1], mib2['B'][1])
    x_max = max(mib1['B'][2], mib2['B'][2])
    y_max = max(mib1['B'][3], mib2['B'][3])
    
    new_w = x_max - x_min + 1
    new_h = y_max - y_min + 1
    n_channels = mib1['I'].shape[2]
    
    # Etendre mib1 dans l'espace commun
    h1, w1 = mib1['I'].shape[:2]
    offset1_x = mib1['B'][0] - x_min
    offset1_y = mib1['B'][1] - y_min
    
    I1_ext = np.zeros((new_h, new_w, n_channels), dtype=np.float64)
    M1_ext = np.zeros((new_h, new_w), dtype=np.float64)
    I1_ext[offset1_y:offset1_y+h1, offset1_x:offset1_x+w1] = mib1['I']
    M1_ext[offset1_y:offset1_y+h1, offset1_x:offset1_x+w1] = mib1['M']
    
    # Pour mib2
    h2, w2 = mib2['I'].shape[:2]
    offset2_x = mib2['B'][0] - x_min
    offset2_y = mib2['B'][1] - y_min
    
    I2_ext = np.zeros((new_h, new_w, n_channels), dtype=np.float64)
    M2_ext = np.zeros((new_h, new_w), dtype=np.float64)
    I2_ext[offset2_y:offset2_y+h2, offset2_x:offset2_x+w2] = mib2['I']
    M2_ext[offset2_y:offset2_y+h2, offset2_x:offset2_x+w2] = mib2['M']
    
    # Fusion selon la formule : (f1*m1 + f2*m2) / (m1 + m2)
    sum_masks = M1_ext + M2_ext
    sum_masks_safe = np.where(sum_masks == 0, 1, sum_masks)
    
    I_out = (I1_ext * M1_ext[:,:,np.newaxis] + I2_ext * M2_ext[:,:,np.newaxis]) / sum_masks_safe[:,:,np.newaxis]  
    
    # Masque résultant : max(m1, m2)
    M_out = np.maximum(M1_ext, M2_ext)
    
    mib_out = {
        'I': I_out,
        'M': M_out,
        'B': (x_min, y_min, x_max, y_max)
    }
    
    return mib_out


def mib_to_image(mib):
    return np.clip(mib['I'], 0, 255).astype(np.uint8)


#%% Fonction principale de mosaïque

def mosaique_2(img1, img2, x1, y1, x2, y2):
    
    # Convertit les images en MIB
    mib1 = i_to_mib(img1)
    mib2 = i_to_mib(img2)
    
    # Calcule l'homographie de img2 vers img1
    H= homography_estimate(x2, y2, x1, y1)
    
    # Transforme mib2 dans le repère de mib1
    mib2_transformed = mib_transform(mib2, H)
    
    ## Utile pour mosaïque à plusieurs images 
    # Calculer l'offset de img1 dans la mosaïque
    x_min = min(mib1['B'][0], mib2_transformed['B'][0])
    y_min = min(mib1['B'][1], mib2_transformed['B'][1])
    
    # Coordonnées des points communs dans la mosaïque
    x1_mos = x1 - x_min
    y1_mos = y1 - y_min
    
    # Fusionne les deux MIB
    mib_result = mib_fusion(mib1, mib2_transformed)
    
    return mib_result, (x1_mos, y1_mos)


def mosaique_plusieurs(images, correspondances):
    
    n = len(images)
    
    # Première fusion : img0 + img1
    x0, y0 = correspondances[0]
    x1, y1 = correspondances[1]
    
    mib_courant, (x_mos, y_mos) = mosaique_2(images[0], images[1], x0, y0, x1, y1)
    
    # Fusionner les images suivantes
    for i in range(2, n):

        xi, yi = correspondances[i]
        mib_courant, (x_mos, y_mos) = mosaique_2(
            mib_to_image(mib_courant), images[i],
            x_mos, y_mos, xi, yi
        )
    return mib_courant
