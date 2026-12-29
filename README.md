# Covering Design Records (La Jolla Covering Repository)

Author: **Md Mushfiqur Rahim** (ORCID: `0009-0003-1021-685X`)

Three verified improvements over published upper bounds in the La Jolla Covering Repository (`coverdata.json`, Zenodo `10779736`), found using Nurmela–Östergård uncovered-guided Simulated Annealing (`guided_numba_hunt.py`, `guided_mega_hunt.py`, `focused_hunt.py`):

| Covering Design | Published Upper | New Verified Upper | Lower Bound |
|---|---:|---:|---:|
| `C(82, 19, 2)` | 25 | **24** | 22 |
| `C(32, 19, 3)` | 11 | **10** | 9 |
| `C(56, 13, 2)` | 25 | **24** | 22 |

## Independent Verification
```bash
python verify.py
```
All explicit block lists are stored in `broken_records.json`.
