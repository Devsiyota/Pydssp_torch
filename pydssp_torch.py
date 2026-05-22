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


import torch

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
    # Raw_energy
    #print("EE", EE)
    e = torch.nn.functional.pad(CONST_Q1Q2 * (1./d_on + 1./d_ch - 1./d_oh - 1./d_cn)*CONST_F, [0,1,1,0])
    if return_e: return e
    e_raw = rearrange(e, '... l1 l2 -> ... l2 l1') # Now raw are C=O
    #print("Raw energy shape", e_raw.shape)
    #print("Raw ENergy:\n")
    #print(e_raw[0, 93, 96])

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


def assign_diff(coord: torch.Tensor, donor_mask: torch.Tensor=None) -> torch.Tensor:
    #print("YES using")
    sig_now = torch.nn.Sigmoid()
    # check input
    coord, org_shape = _check_input(coord)
    # get hydrogen bond map
    hbmap = get_hbond_map_diff(coord, donor_mask=donor_mask)
    hbmap_temp = hbmap
    hbmap_temp = hbmap_temp.squeeze(0)
    hbmap = rearrange(hbmap, '... l1 l2 -> ... l2 l1') # convert into "i:C=O, j:N-H" form # Just taking the transpose!
    # identify turn 3, 4, 5
    t3 = torch.diagonal(hbmap, dim1=-2, dim2=-1, offset=3) # just take i, j=i+3 element of energy matric(hbmap). i is acceptor (C=O) and j be the donar (N-H)
    t4 = torch.diagonal(hbmap, dim1=-2, dim2=-1, offset=4)
    #print("t4", t4)
    t5 = torch.diagonal(hbmap, dim1=-2, dim2=-1, offset=5)
    turn3 = (torch.tanh((torch.log(t3+1.0e-10)+2.3025850929940455)*1.0)+1.0)*0.5 # modifiy the energy with some formula
    turn4 = (torch.tanh((torch.log(t4+1.0e-10)+2.3025850929940455)*1.0)+1.0)*0.5
    #print("turn4", turn4)
    turn5 = (torch.tanh((torch.log(t5+1.0e-10)+2.3025850929940455)*1.0)+1.0)*0.5
    #print("turn5", turn5)

    # assignment of helical sses
    h3 = torch.nn.functional.pad(turn3[:,:-1] * turn3[:,1:], [1,3]) # [1,3] mean add one zero at start and three zeroes at the end.
    h4 = torch.nn.functional.pad(turn4[:,:-1] * turn4[:,1:], [1,4]) # multiply two consecutive helix score, to find if have 2 consecutive helix. 
    #print("h4_pad", h4)
    h5 = torch.nn.functional.pad(turn5[:,:-1] * turn5[:,1:], [1,5])
    # helix4 first
    helix4 = h4 + torch.roll(h4, 1, 1) + torch.roll(h4, 2, 1) + torch.roll(h4, 3, 1) # torch.roll(h4, 1, 1) is same as h[i-1] ih h is h[i]. and others are likewise.
    #print("helix4", helix4)
    helix4 = helix4/4.0
    #print("helix4", helix4.shape)
    h3 = h3 * (1.0-torch.roll(helix4, -1, 1)) * (1.0-helix4) # helix4 is higher prioritized
    #print((1.0-torch.roll(helix4, -1, 1)))
    #print((1.0-helix4))
    #print((1.0-torch.roll(helix4, -1, 1))*(1.0-helix4))
    #print("h5", h5)
    #print("helix4", helix4)
    h5 = h5 * (1.0-torch.roll(helix4, -1, 1)) * (1.0-helix4) # helix4 is higher prioritized
    #print((1.0-torch.roll(helix4, -1, 1)) * (1.0-helix4))
    #print("h5_after", h5)
    helix3 = h3 + torch.roll(h3, 1, 1) + torch.roll(h3, 2, 1)
    helix5 = h5 + torch.roll(h5, 1, 1) + torch.roll(h5, 2, 1) + torch.roll(h5, 3, 1) + torch.roll(h5, 4, 1)
    #print("helix5", helix5)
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
    #p_ladder = (torch.tanh((torch.log(b1+1.0e-10)+1.6094379124341003)*1.0)+1.0)*0.5 # convert score into probability
    p_ladder = piecewise_beta(b1)
    # H, E, L of C3
    h1 = helix3 + helix4 + helix5
    #h1 = helix4
    #print("helix3", helix3)
    #print("helix4", helix4)
    #print("helix5", helix5)
    #print("h1", h1[0, 75].item())
    p_helix = (torch.tanh((torch.log(h1+1.0e-10)+2.3025850929940455)*1.0)+1.0)*0.5 # convery score into probability for helix
    p_strand = p_ladder
    p_hub = p_helix + p_strand - p_helix * p_strand  # P(H ∪ B)
    p_loop = 1.0 - p_hub
    #p_loop = 1.0-torch.clamp(p_helix+p_strand,min=0.0,max=1.0)
    onehot = torch.stack([p_loop, p_helix, p_strand], dim=-1) # this gives probability for an amino acid i being in loop, helix and sheet
    onehot = onehot.squeeze(0) if len(org_shape)==3 else onehot
    onehot = onehot / (onehot.sum(dim=-1, keepdim=True) + 1e-10)
    return hbmap, onehot


