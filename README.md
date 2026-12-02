# BH@H Visualization Toolkit

![mesh wave](assets/mesh_wave2D.png)


This BH@H Visualization Toolkit provides a foundation for visualizing simulation data produced by the [BlackHoles@Home](https://blackholesathome.net/) project (and others) using Python and [Mayavi](https://docs.enthought.com/mayavi/mayavi/). 

</br>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT) ![Uses Mayavi](https://img.shields.io/badge/uses-Mayavi-yellow.svg) ![Uses PyVista](https://img.shields.io/badge/uses-PyVista-purple.svg) ![Contributions Welcome](https://img.shields.io/badge/Contributions-Welcome!-brightgreen)

### Mayavi Deprecation Note:
Mayavi, which these codes have used since the previous generation of our group's undergrads, is no longer actively maintained and is incompatible with some of the more recent versions of Python. For this reason, I'll be porting them over to PyVista, a very similar library that is also built on top of VTK. Some of the older visualization style scripts won't be included since we don't use them anymore, but it's still possible to use them with Mayavi (using specific versions of some dependencies), or simply port it yourself (maybe ask your favorite LLM, and please feel more than welcome to open a PR).

## Usage

Whether you have your own data or you'd like to use existing databases, simply clone this repository into a new folder and navigate to [the comprehensive step-by-step guide](jupyter_notebooks/Tutorial-Start_to_Finish-Psi4_to_mp4.ipynb) to create your first movie!

The [`primary_scripts`](primary_scripts) folder has all you need to make a polished 3D movie using either $\psi_4$ or strain ($h$) data from your own runs using Einstein Toolkit/BH@H or existing simulations from the SXS and RIT databases.
The [`auxiliary_scripts`](auxiliary_scripts) folder is mostly older or incomplete (not compatible with all data types) visualization styles I experimented with, but they should all work with the SXS database if you're curious. They're typically lacking the trajectory recreation and warped horizon plotting required for RIT and BH@H data, respectively. As with everything else, this is an old (pre-LLM) problem and probably simple to slide some code in from the newer scripts, so please go ham if you want to see 2D wave surfaces or some of the more exotic ideas I had.

To use the scripts, run the following lines to get started:

#### Windows

```
git clone https://github.com/RalsG/bh_vis.git
cd bh_vis
Python -m venv .venv
.venv/scripts/Activate.ps1
pip install -r requirements.txt
```

#### UNIX/OSX

```
git clone https://github.com/RalsG/bh_vis.git
cd bh_vis
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To use these scripts with your own data, take a look at the [`primary_scripts/psi4_to_strain.py`](primary_scripts/psi4_to_strain.py) file, which (as the name suggests) converts $\psi_4$ data stored as time series SWSH coefficients into strain ($h$) stored in the same way. It requires the extraction radius and minimum and maximum $\mathcal{l}$ numbers (integer degree) of your data, as well as the final time step size and a cutoff factor to trim longer signals. This option is designed to work with BH@H data, so the final visualization script will prefer horizon data from the BlackHoles@Home Apparent Horizon Algorithm (BHaHAHA). As mentioned below, capability for additional data formats is welcome.

### Example Visualization
Created with [`primary_scripts/new_vis_styles.py`](primary_scripts/new_vis_styles.py)

https://github.com/user-attachments/assets/de62b078-bb70-46eb-bff7-e95a682ba7f0

## Resources

If you haven't already, check out [(bh@h)](https://blackholesathome.net/blackholesathome_homepage-en_US.html) to volunteer some of your processing power for the simulation of black hole collisions! And in the meantime, further data to be visualized can be found from the following sources:

1. [(Zenodo GW150914)](https://zenodo.org/records/155394)
2. [(SXS Collaboration)](https://data.black-holes.org/waveforms/index.html)
## Contributing

Pull requests and forks are welcome!
