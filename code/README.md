# On acoustic properties of liquid oxygen in magnetic fields

## Running the checks

Keep the Python files together and run commands from this directory. The default calculations use Python 3.9 or later and its standard library. The programs print to standard output. The four recorded runs used Python 3.12.16.

| Command | Calculation | Recorded output |
| --- | --- | --- |
| `python3 -B oxygen.py` | Pulse calibration and sharp spectral bounds | [oxygen.txt](output/oxygen.txt) |
| `python3 -B volume.py` | Volume, compliance and density correction | |
| `python3 -B pairs.py` | Exchange distributions and singlet depletion | |
| `python3 -B dynamics.py` | Relaxation of a pair and magnetic response | |
| `python3 -B optics.py` | Optical areas and the product of intensity and time | |
| `python3 -B rearrange.py` | Field dependence of the conditional rearrangement rate | |
| `python3 -B powers.py` | Elastic correction and admissible integer powers | [powers.txt](output/powers.txt) |
| `python3 -B baseline.py` | The same test with a line present at zero field | [baseline.txt](output/baseline.txt) |
| `python3 -B capture.py` | Spin selection for four molecules | |
| `python3 -B switching.py` | Time evolution during an exchange of partners | |
| `python3 -B temperature.py` | Field and temperature comparisons | |
| `python3 -B comparison.py` | Selection of one or both outgoing singlets | |
| `python3 -B pressure.py` | Contact virials and pressure fluctuations | |
| `python3 -B ramps.py` | Monotone exchanges, linear ramps and the zero field bound | [ramps.txt](output/ramps.txt) |
| `python3 -B elasticity.py` | Two frequency tests of the elastic contribution | |

## Reading the results

The input values taken from graphs are explicit in the programs. The paper describes the reading intervals and the assumptions used to transfer data between temperatures and frequencies. The numerical examples include rounded floating point results. The scripts identify which inequalities use rational bounds.

For the pressure comparison in Section 12, look for `excess ceiling` in the output of `ramps.py`. The first line gives 130.988 for the upper bound and 0.2471954 for the corresponding missing fraction. In the example with a pause the line alone costs about 18.60 units at zero field. The column labeled `11+L` illustrates why adding the whole reference loss to this line would count part of the loss twice.

## Optional checks of the figures

The figures are from T. Nomura et al., Physical properties of liquid oxygen under ultrahigh magnetic fields, Phys. Rev. B 104 (2021), 224423, [arXiv:2109.05189](https://arxiv.org/abs/2109.05189). These optional checks require Pillow and the indicated full page images. Images are not included. Rasterization can change the last pixels of a curve.

Use 1224 by 1584 pixel images of pages 4 and 8 for the first four commands. The last command takes an RGB image of page 4 at 1187 by 1536 pixels.

~~~sh
python3 -B pairs.py --raster page4.png
python3 -B dynamics.py --raster page4.png
python3 -B optics.py --raster page8.png
python3 -B rearrange.py --raster page8.png
python3 -B temperature.py page4-small.png
~~~
