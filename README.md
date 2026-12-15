# Chromosome association model

Monte Carlo model of the chance expectation of centromere (CEN) association with its
homologous CEN' and with any other locus of the homologous chromosome in a mouse
spermatogonial nucleus (3D).

## Requirements
Python >= 3.9 and NumPy (`pip install -r requirements.txt`). Tested with Python 3.12 and NumPy 2.x.

## Usage
Edit the PARAMETERS section at the top of `association_model.py` (nuclear radius, phi, f,
CEN size, association threshold, chromosome sizes) and run:

    python association_model.py

Output: `association_model_results.txt` and `association_model_centromere.csv`
(% of all nuclei, mean and 95% CI).

## Model
See the comment block at the top of `association_model.py`.

## Citation
See `CITATION.cff` (Zenodo DOI: add after the first release).

## License
MIT
