# Reference data

All files come from the NASA Langley Turbulence Modeling Resource (TMR), https://turbmodels.larc.nasa.gov/.
They are US Government works and in the public domain.

They were retrieved on 2026-12-23 through the Internet Archive (web.archive.org), because the live site's
HTTPS certificate did not match its hostname from this network. File contents are unchanged.

| File | Content | Original source |
|---|---|---|
| `CLCD_Ladson_expdata.dat` | NACA 0012 CL and CD against α, Re 6 million, M 0.15, tripped with 80, 120 and 180 grit | Ladson, NASA TM-4074 (1988) |
| `CP_Gregory_expdata.dat` | NACA 0012 upper-surface Cp at α = 0°, 10° and 15°, Re 2.88 million (digitised, approximate) | Gregory & O'Reilly, ARC R&M 3726 (1970) |
| `0012.mccroskeydata.cl.dat` | Best-fit lift slope at Re 6 million, M 0.15 | McCroskey, AGARD CP-429 (1988) |
| `case_2308.dat` | ONERA M6 surface Cp at 7 span stations: M 0.8395, α 3.06°, Re_MAC 11.72 million | Schmitt & Charpin, AGARD AR-138 (1979) |
| `profile_ONERA-D.dat` | ONERA D section coordinates | TMR ONERA M6 page |

## Reference CFD values quoted in the validation criteria

From the TMR page "2D NACA 0012 Airfoil Validation – SA Model Results": M 0.15, Re 6 million.

| Code | CL (α = 10°) | CL (α = 15°) | CD (α = 0°) | CD (α = 10°) | CD (α = 15°) |
|---|---|---|---|---|---|
| CFL3D | 1.0909 | 1.5461 | 0.00819 | 0.01231 | 0.02124 |
| FUN3D | 1.0983 | 1.5547 | 0.00812 | 0.01242 | 0.02159 |
| NTS | 1.0891 | 1.5461 | 0.00813 | 0.01243 | 0.02105 |

The TMR page reports that its seven codes agree to within 1 % in lift and 4 % in drag on the same 897 × 257 grid.

ONERA M6 reference geometry (TMR, root chord = 1):

- S_ref = 1.15315084119231
- MAC = 0.801672958512342
- semispan = 1.47601797621980
- moment centre at the origin
