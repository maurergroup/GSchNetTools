from dscribe.descriptors.descriptor import Descriptor
from dscribe.descriptors import SOAP, MBTR

def bond_order_to_string(n):
    d = {
        1: 'single',
        2: 'double',
        3: 'triple',
        4: 'quadruple',
        5: 'quintuple',
        6: 'sextuple',
        7: 'septuple',
        8: 'octuple'
    }
    try:
        return d[n]
    except KeyError:
        raise KeyError('Unknown bond order specified.')


def create_desc_gen(desc_type, elements) -> Descriptor:
    '''Creates a descriptor generator object which can be called under a common name.
    
    Descriptor generators are created by DScribe and can be used to generate
    the structural descriptors (SOAP or MBTR) for large batches of molecules
    in parallel.

    Returns:
        The descriptor generator object, which can be called with `desc.create()`
        to generate descriptors for a set of molecules.
    '''
    if desc_type == 'SOAP':
        desc = SOAP(
            species = elements, # List of the elements which the descriptor can accept
            periodic = False,   # We are only studying isolated molecules
            r_cut = 3.5,        # Cutoff for local region in Angstroms
            n_max = 8,          # Number of radial basis functions
            l_max = 6,          # Maximum degree of spherical harmonics
            average='inner'     # Averaging over all sites to create a global descriptor.
        )
    elif desc_type == 'MBTR':
        desc = MBTR(
            species = elements, 
            k2 = {
            "geometry": {"function": "distance"},
            "grid": {"min": 0.0, "max": 10.0, "sigma": 0.1, "n": 50},
            "weighting": {"function": "exp", "scale": 0.75, "threshold": 1e-2}
            },
            k3 = {
                "geometry": {"function": "angle"},
                "grid": {"min": 0, "max": 180, "sigma": 5, "n": 50},
                "weighting" : {"function": "exp", "scale": 0.5, "threshold": 1e-3}
            }, 
            periodic = False,
            normalization = 'l2_each',
            flatten=True
        )
    else:
        raise ValueError(f'Descriptor type {desc_type} is unknown.')
    
    return desc