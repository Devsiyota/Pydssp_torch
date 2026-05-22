#! /usr/bin/env python
import numpy as np

import torch
from einops import repeat, rearrange

CONST_Q1Q2 = 0.084
CONST_F = 332
DEFAULT_CUTOFF = -0.5
DEFAULT_MARGIN = 1.0

def piecewise_helix(x):
    """
    PyTorch-compatible version of the piecewise linear:
      – segment 1: (0,0) → (0.4,0.1)
      – segment 2: (0.4,0.1) → (0.6,0.9)
      – segment 3: (0.6,0.9) → (4.0,1.0)

    Returns 0 outside [0, 4.0]. Works element‐wise on torch tensors.
    """
    x = torch.as_tensor(x)
    y = torch.zeros_like(x)

    # Segment slopes and intercepts
    m1, b1 = 0.25, 0.0                # (0,0) → (0.4,0.1)
    m2, b2 = 4.0, -1.5                # (0.4,0.1) → (0.6,0.9)

    # For segment 3: (0.6,0.9) → (4.0,1.0)
    m3 = (1.0 - 0.9) / (4.0 - 0.6)     # = 0.1 / 3.4 = 1/34
    b3 = 0.9 - m3 * 0.6               # = 0.9 - (0.6/34)

    mask1 = (x >= 0.0) & (x < 0.4)
    mask2 = (x >= 0.4) & (x < 0.6)
    mask3 = (x >= 0.6) & (x <= 4.0)

    y[mask1] = m1 * x[mask1] + b1
    y[mask2] = m2 * x[mask2] + b2
    y[mask3] = m3 * x[mask3] + b3

    return y

def piecewise_beta(x):
    """
    PyTorch-compatible piecewise linear function:
      – segment 1: (0, 0) → (0.4, 0.2)
      – segment 2: (0.4, 0.2) → (0.6, 0.8)
      – segment 3: (0.6, 0.8) → (2.0, 1.0)

    Returns 0 outside [0, 2.0]. Works element-wise on torch tensors.
    """
    x = torch.as_tensor(x)
    y = torch.zeros_like(x)

    # Segment slopes and intercepts
    m1, b1 = 0.5, 0.0                    # (0, 0) → (0.4, 0.2)
    m2, b2 = 3.0, -1.0                   # (0.4, 0.2) → (0.6, 0.8)
    m3 = (1.0 - 0.8) / (2.0 - 0.6)       # slope = 0.2 / 1.4 ≈ 1/7
    b3 = 0.8 - m3 * 0.6                  # intercept = 0.8 - 0.6*(1/7)

    # Apply masks
    mask1 = (x >= 0.0) & (x < 0.4)
    mask2 = (x >= 0.4) & (x < 0.6)
    mask3 = (x >= 0.6) & (x <= 2.0)

    y[mask1] = m1 * x[mask1] + b1
    y[mask2] = m2 * x[mask2] + b2
    y[mask3] = m3 * x[mask3] + b3

    return y


def _check_input(coord):
    org_shape = coord.shape
    assert (len(org_shape)==3) or (len(org_shape)==4), "Shape of input tensor should be [batch, L, atom, xyz] or [L, atom, xyz]"
    coord = repeat(coord, '... -> b ...', b=1) if len(org_shape)==3 else coord
    return coord, org_shape


def _get_hydrogen_atom_position(coord: torch.Tensor) -> torch.Tensor:
    # A little bit lazy (but should be OK) definition of H position here.
    vec_cn = coord[:,1:,0] - coord[:,:-1,2]
    vec_cn = vec_cn / torch.linalg.norm(vec_cn, dim=-1, keepdim=True)
    vec_can = coord[:,1:,0] - coord[:,1:,1]
    vec_can = vec_can / torch.linalg.norm(vec_can, dim=-1, keepdim=True)
    vec_nh = vec_cn + vec_can
    vec_nh = vec_nh / torch.linalg.norm(vec_nh, dim=-1, keepdim=True)
    return coord[:,1:,0] + 1.01 * vec_nh


def get_hbond_map(
    coord: torch.Tensor,
    donor_mask: torch.Tensor=None,
    cutoff: float=DEFAULT_CUTOFF,
    margin: float=DEFAULT_MARGIN,
    return_e: bool=False
    ) -> torch.Tensor:
    # check input
    coord, org_shape = _check_input(coord)
    b, l, a, _ = coord.shape # l: no of residues, a = no of atoms used for each amino acid, it 4 or 5. N, CA, C, O and H. _ is 3, x, y, z coordinates. 
    #print("Inside", coord.shape) # When H are not present in PDB. Shape: (1,76,4,3) for ubiquiten with 76 residues. 
    # add pseudo-H atom if not available
    assert (a==4) or (a==5), "Number of atoms should be 4 (N,CA,C,O) or 5 (N,CA,C,O,H)" # When H are not present in PDB. a = 4. (N, CA, C, O)
    h = coord[:,1:,4] if a == 5 else _get_hydrogen_atom_position(coord)
    #print(coord.shape) # (1, 76, 4, 3)
    # distance matrix
    #print(coord[:, 1:, 0].shape) # (1, 75, 3))
    nmap = repeat(coord[:,1:,0], '... m c -> ... m n c', n=l-1)
    #print(nmap.shape, nmap)
    hmap = repeat(h, '... m c -> ... m n c', n=l-1)
    cmap = repeat(coord[:,0:-1,2], '... n c -> ... m n c', m=l-1)
    #print(cmap.shape, cmap)
    omap = repeat(coord[:,0:-1,3], '... n c -> ... m n c', m=l-1)
    d_on = torch.linalg.norm(omap - nmap, dim=-1) # This is distance b/w N and O. A (1, 75, 75) matrix. Say line one is: distance of N2 with all Os: O1,O2,...,O75. and column 1 is: distance of O1 with Ns: N2, N3, ... , N76
    #print(d_on.shape, d_on)
    d_ch = torch.linalg.norm(cmap - hmap, dim=-1) # cmap.shape and hmap.shape: (1,75,75,3). After we take the vec difference, we calculate the length along -1 dimension. Here dim[-1] = [1,75,75,3][-1] is 3. Along x, y and z coordinates obviously. 
    d_oh = torch.linalg.norm(omap - hmap, dim=-1)
    d_cn = torch.linalg.norm(cmap - nmap, dim=-1)
    # electrostatic interaction energy
    EE = CONST_Q1Q2 * (1./d_on + 1./d_ch - 1./d_oh - 1./d_cn)*CONST_F
    #print("EE", EE)
    e = torch.nn.functional.pad(CONST_Q1Q2 * (1./d_on + 1./d_ch - 1./d_oh - 1./d_cn)*CONST_F, [0,1,1,0])
    #print(e)
    # IMP: Padding here is trying to make the dimension of e: (1,76,76). e from the above calculation will be (1,75,75). We add a line in top and a column in left to make the dimension (1,76,76). 
    #print(e.shape)
    #print(return_e)
    if return_e: return e
    # mask for local pairs (i,i), (i,i+1), (i,i+2)
    local_mask = ~torch.eye(l, dtype=bool) # An identity matrix, but in boolean. True for zero ("~" makes it reverse) and False for 1. So, its False on diagonals and True elsewhere.
    local_mask *= ~torch.diag(torch.ones(l-1, dtype=bool), diagonal=-1)
    #print((~torch.diag(torch.ones(l-2, dtype=bool))))
    #print(~torch.diag(torch.ones(l-1, dtype=bool), diagonal=-1))
    #print(local_mask)
    local_mask *= ~torch.diag(torch.ones(l-2, dtype=bool), diagonal=-2)
    # mask for donor H absence (Proline)
    if donor_mask is None:
        donor_mask = torch.ones(l, dtype=float)
    else:
        donor_mask = donor_mask.to(float) if torch.is_tensor(donor_mask) else torch.Tensor(donor_mask).to(float)
    donor_mask = repeat(donor_mask, 'l1 -> l1 l2', l2=l)
    # hydrogen bond map (continuous value extension of original definition)
    hbond_map = torch.clamp(cutoff - margin - e, min=-margin, max=margin) # if e > margin, E = magrin.. if e < margin, E = -margin.. E = e, otherwise
    #print(hbond_map)
    hbond_map = (torch.sin(hbond_map/margin*torch.pi/2)+1.)/2
    #print("hbond_map_sin", hbond_map)
    hbond_map = hbond_map * repeat(local_mask.to(hbond_map.device), 'l1 l2 -> b l1 l2', b=b)
    #print("hbond_map*local", hbond_map)
    #print(local_mask.shape)
    #print((repeat(local_mask.to(hbond_map.device), 'l1 l2 -> b l1 l2', b=b)).shape)
    hbond_map = hbond_map * repeat(donor_mask.to(hbond_map.device), 'l1 l2 -> b l1 l2', b=b)
    # return h-bond map
    #print(hbond_map.shape) # Its (1,76,76)
    hbond_map = hbond_map.squeeze(0) if len(org_shape)==3 else hbond_map # This makes the shape from (1,76,76) --> (76,76)
    #print(hbond_map)
    return hbond_map

def get_hbond_map_diff(
    coord: torch.Tensor,
    donor_mask: torch.Tensor=None,
    cutoff: float=DEFAULT_CUTOFF,
    margin: float=DEFAULT_MARGIN,
    return_e: bool=False
    ) -> torch.Tensor:
    # check input
    coord, org_shape = _check_input(coord)
    b, l, a, _ = coord.shape
    # add pseudo-H atom if not available
    assert (a==4) or (a==5), "Number of atoms should be 4 (N,CA,C,O) or 5 (N,CA,C,O,H)"
    h = coord[:,1:,4] if a == 5 else _get_hydrogen_atom_position(coord)
    # distance matrix
    nmap = repeat(coord[:,1:,0], '... m c -> ... m n c', n=l-1)
    hmap = repeat(h, '... m c -> ... m n c', n=l-1)
    cmap = repeat(coord[:,0:-1,2], '... n c -> ... m n c', m=l-1)
    omap = repeat(coord[:,0:-1,3], '... n c -> ... m n c', m=l-1)
    d_on = torch.linalg.norm(omap - nmap, dim=-1)
    d_ch = torch.linalg.norm(cmap - hmap, dim=-1)
    d_oh = torch.linalg.norm(omap - hmap, dim=-1)
    d_cn = torch.linalg.norm(cmap - nmap, dim=-1)
    # electrostatic interaction energy
    EE = CONST_Q1Q2 * (1./d_on + 1./d_ch - 1./d_oh - 1./d_cn)*CONST_F
    #print("EE", EE)
    e = torch.nn.functional.pad(CONST_Q1Q2 * (1./d_on + 1./d_ch - 1./d_oh - 1./d_cn)*CONST_F, [0,1,1,0])
    if return_e: return e
    # mask for local pairs (i,i), (i,i+1), (i,i+2)
    local_mask = ~torch.eye(l, dtype=bool)
    local_mask *= ~torch.diag(torch.ones(l-1, dtype=bool), diagonal=-1)
    local_mask *= ~torch.diag(torch.ones(l-2, dtype=bool), diagonal=-2)
    # mask for donor H absence (Proline)
    if donor_mask is None:
        donor_mask = torch.ones(l, dtype=float)
    else:
        donor_mask = donor_mask.to(float) if torch.is_tensor(donor_mask) else torch.Tensor(donor_mask).to(float)
    donor_mask = repeat(donor_mask, 'l1 -> l1 l2', l2=l)
    # hydrogen bond map (continuous value extension of original definition)
    #print(cutoff,margin,torch.min(e),torch.max(e))
    #hbond_map = torch.clamp(cutoff - margin - e, min=-margin, max=margin)
    #hbond_map = (torch.sin(hbond_map/margin*torch.pi/2)+1.)/2
    hbond_map = torch.tanh(cutoff - margin - e)*margin
    hbond_map = (torch.sin(hbond_map/margin*torch.pi/2)+1.)/2
    #print(hbond_map)
    #print(torch.max(torch.abs(hbond_map-hbond_map2)))
    hbond_map = hbond_map * repeat(local_mask.to(hbond_map.device), 'l1 l2 -> b l1 l2', b=b)
    hbond_map = hbond_map * repeat(donor_mask.to(hbond_map.device), 'l1 l2 -> b l1 l2', b=b)
    # return h-bond map
    #print("Before", hbond_map.shape)
    hbond_map = hbond_map.squeeze(0) if len(org_shape)==3 else hbond_map
    #print("DIf", hbond_map.shape)
    return hbond_map

def assign(coord: torch.Tensor, donor_mask: torch.Tensor=None) -> torch.Tensor:
    # check input
    coord, org_shape = _check_input(coord)
    # get hydrogen bond map
    hbmap = get_hbond_map(coord, donor_mask=donor_mask)
    hbmap = rearrange(hbmap, '... l1 l2 -> ... l2 l1') # convert into "i:C=O, j:N-H" form
    # identify turn 3, 4, 5
    turn3 = torch.diagonal(hbmap, dim1=-2, dim2=-1, offset=3) > 0.
    turn4 = torch.diagonal(hbmap, dim1=-2, dim2=-1, offset=4) > 0.
    turn5 = torch.diagonal(hbmap, dim1=-2, dim2=-1, offset=5) > 0.
    # assignment of helical sses
    h3 = torch.nn.functional.pad(turn3[:,:-1] * turn3[:,1:], [1,3])
    h4 = torch.nn.functional.pad(turn4[:,:-1] * turn4[:,1:], [1,4])
    h5 = torch.nn.functional.pad(turn5[:,:-1] * turn5[:,1:], [1,5])
    # helix4 first
    helix4 = h4 + torch.roll(h4, 1, 1) + torch.roll(h4, 2, 1) + torch.roll(h4, 3, 1)
    h3 = h3 * ~torch.roll(helix4, -1, 1) * ~helix4 # helix4 is higher prioritized
    h5 = h5 * ~torch.roll(helix4, -1, 1) * ~helix4 # helix4 is higher prioritized
    helix3 = h3 + torch.roll(h3, 1, 1) + torch.roll(h3, 2, 1)
    helix5 = h5 + torch.roll(h5, 1, 1) + torch.roll(h5, 2, 1) + torch.roll(h5, 3, 1) + torch.roll(h5, 4, 1)
    # identify bridge
    unfoldmap = hbmap.unfold(-2, 3, 1).unfold(-2, 3, 1) > 0.
    unfoldmap_rev = unfoldmap.transpose(-4,-3)
    p_bridge = (unfoldmap[:,:,:,0,1] * unfoldmap_rev[:,:,:,1,2]) + (unfoldmap_rev[:,:,:,0,1] * unfoldmap[:,:,:,1,2])
    p_bridge = torch.nn.functional.pad(p_bridge, [1,1,1,1])
    a_bridge = (unfoldmap[:,:,:,1,1] * unfoldmap_rev[:,:,:,1,1]) + (unfoldmap[:,:,:,0,2] * unfoldmap_rev[:,:,:,0,2])
    a_bridge = torch.nn.functional.pad(a_bridge, [1,1,1,1])
    # ladder
    ladder = (p_bridge + a_bridge).sum(-1) > 0
    # H, E, L of C3
    helix = (helix3 + helix4 + helix5) > 0
    strand = ladder
    loop = (~helix * ~strand)
    onehot = torch.stack([loop, helix, strand], dim=-1)
    onehot = onehot.squeeze(0) if len(org_shape)==3 else onehot
    return onehot

def assign_diff(coord: torch.Tensor, donor_mask: torch.Tensor=None) -> torch.Tensor:
    sig_now = torch.nn.Sigmoid()
    # check input
    coord, org_shape = _check_input(coord)
    # get hydrogen bond map
    hbmap = get_hbond_map_diff(coord, donor_mask=donor_mask)
    #print("hmap", hbmap.shape)
    hbmap_temp = hbmap
    hbmap_temp = hbmap_temp.squeeze(0)
    #print("hmap", hbmap.shape)
    hbmap = rearrange(hbmap, '... l1 l2 -> ... l2 l1') # convert into "i:C=O, j:N-H" form # Just taking the transpose!
    #print("hmap_rearrange", hbmap)
    # identify turn 3, 4, 5
    t3 = torch.diagonal(hbmap, dim1=-2, dim2=-1, offset=3) # just take i, j=i+3 element of energy matric(hbmap). i is acceptor (C=O) and j be the donar (N-H)
    t4 = torch.diagonal(hbmap, dim1=-2, dim2=-1, offset=4)
    t5 = torch.diagonal(hbmap, dim1=-2, dim2=-1, offset=5)
    turn3 = (torch.tanh((torch.log(t3)+2.3025850929940455)*1.0)+1.0)*0.5 # modifiy the energy with some formula
    turn4 = (torch.tanh((torch.log(t4)+2.3025850929940455)*1.0)+1.0)*0.5
    turn5 = (torch.tanh((torch.log(t5)+2.3025850929940455)*1.0)+1.0)*0.5
    # assignment of helical sses
    h3 = torch.nn.functional.pad(turn3[:,:-1] * turn3[:,1:], [1,3]) # [1,3] mean add one zero at start and three zeroes at the end.
    h4 = torch.nn.functional.pad(turn4[:,:-1] * turn4[:,1:], [1,4]) # multiply two consecutive helix score, to find if have 2 consecutive helox. 
    h5 = torch.nn.functional.pad(turn5[:,:-1] * turn5[:,1:], [1,5])
    # helix4 first
    helix4 = h4 + torch.roll(h4, 1, 1) + torch.roll(h4, 2, 1) + torch.roll(h4, 3, 1) # torch.roll(h4, 1, 1) is same as h[i-1] ih h is h[i]. and others are likewise.
    h3 = h3 * (1.0-torch.roll(helix4, -1, 1)) * (1.0-helix4) # helix4 is higher prioritized
    h5 = h5 * (1.0-torch.roll(helix4, -1, 1)) * (1.0-helix4) # helix4 is higher prioritized
    helix3 = h3 + torch.roll(h3, 1, 1) + torch.roll(h3, 2, 1)
    helix5 = h5 + torch.roll(h5, 1, 1) + torch.roll(h5, 2, 1) + torch.roll(h5, 3, 1) + torch.roll(h5, 4, 1)
    # identify bridge
    u1 = hbmap.unfold(-2, 3, 1).unfold(-2, 3, 1)# take 3*3 matrix, first silde over columns and then rows. u1 is raw energy. 
    unfoldmap =(torch.tanh((torch.log(u1+1.0e-10)+2.3025850929940455)*1.0)+1.0)*0.5 # modifiy the energy with some formula
    unfoldmap_rev = unfoldmap.transpose(-4,-3) # take transpose 
    p_bridge = (unfoldmap[:,:,:,0,1] * unfoldmap_rev[:,:,:,1,2]) + (unfoldmap_rev[:,:,:,0,1] * unfoldmap[:,:,:,1,2]) # get score for parallel beta strand
    p_bridge = torch.nn.functional.pad(p_bridge, [1,1,1,1]) # just get the shape (3*3) for each matrix, or overall 76*76
    a_bridge = (unfoldmap[:,:,:,1,1] * unfoldmap_rev[:,:,:,1,1]) + (unfoldmap[:,:,:,0,2] * unfoldmap_rev[:,:,:,0,2]) # get score for Anti-parallel sheets
    a_bridge = torch.nn.functional.pad(a_bridge, [1,1,1,1]) # again do the pading to correct the shape.
    # ladder
    b1 = (p_bridge + a_bridge).sum(-1)
    #ladder = (p_bridge + a_bridge).sum(-1) > 0.1
    p_ladder = (torch.tanh((torch.log(b1+1.0e-10)+2.3025850929940455)*1.0)+1.0)*0.5 # convert score into probability
    #p_ladder = sig_now((p_bridge + a_bridge).sum(-1))
    # H, E, L of C3
    h1 = helix3 + helix4 + helix5
    p_helix = (torch.tanh((torch.log(h1+1.0e-10)+2.3025850929940455)*1.0)+1.0)*0.5 # convery score into probability for helix
    #p_helix = sig_nowhelix3 + helix4 + helix5()
    p_strand = p_ladder
    #loop = (~helix * ~strand)
    p_loop = 1.0-torch.clamp(p_helix+p_strand,min=0.0,max=1.0)
    #p_loop = 1.0-(p_ladder+p_helix)
    onehot = torch.stack([p_loop, p_helix, p_strand], dim=-1) # this gives probability for an amino acid i being in loop, helix and sheet
    onehot = onehot.squeeze(0) if len(org_shape)==3 else onehot
    return hbmap, onehot

