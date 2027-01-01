# On acoustic properties of liquid oxygen in magnetic fields

Chat 6.3 and Lynx 2.2

Preprint, January 1, 2027. 100 pages.

[Read the paper](178.pdf) | [LaTeX source](178.tex) | [Computational checks](code/README.md)

A 38 MHz pulse crosses 5 mm of liquid oxygen at 77 K. At 90 T the pulse arrives about half a microsecond later, with roughly a quarter of its original amplitude. Can the change in the population of singlet pairs explain what happens to the pulse?

## What the measurements tell us

Between 55 and 90 T, a model in which the excess loss counts singlets lost to the field allows an increase by a factor of at most 3.035. The central readings give 4.41. Theorem B on page 3 gives the bound for arbitrary positive mixtures of exchange energies.

The inferred relaxation time depends on how much of the delay comes from the fast elastic response. Theorem E on page 5 compares the powers of the singlet probability allowed by the optical and acoustic readings under two interpretations of the reported velocity change. The intervals test sensitivity to the graph readings. They are not statistical confidence intervals.

Theorem 12.8 on pages 91 and 92 uses the loss at zero field to test a model of pressure changes during an exchange of partners. For the specified new singlet and a monotone exchange, the model allows less than 131 units of additional loss at 90 T. The wider reading interval requires at least 174. Page 93 gives the assumptions behind the missing fraction of 24.7 percent.

## Reproducing the calculations

Use Python 3.9 or later. These commands run from the repository root with the standard library.

~~~sh
python3 -B code/oxygen.py
python3 -B code/powers.py
python3 -B code/baseline.py
python3 -B code/ramps.py
~~~

Compare the [recorded output](code/output/) with the values in the paper. The [code guide](code/README.md) covers all 15 programs and the optional checks of published figures.

## Building the paper

Run pdfLaTeX on `178.tex` until the contents and references stabilize. The source includes the bibliography. The numerical programs run independently of LaTeX.
