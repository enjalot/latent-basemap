# Coordinate reconstruction and request cost

Generated November 07, 2026, 11:58 AM EST. Original-conditioned normalized head MSE below is a diagnostic, not a deployable placement or model-selection score. A uses exact query-like/self-ID-excluded training labels and original conditioning; query labels are measurement only. All product quality and saved product coordinates continue to use the frozen learned router.

All-A means weight rows, while the fitting objective averages anchors in each parent then sums parents. The parent-mean column below averages the16 per-parent means; multiply by16 for the corresponding parent sum. Query panels have different roles: fitted_A overlaps training support; development, fitted_B/C and calibration retain their inherited roles. Distribution summaries are descriptive, not confidence limits.

| Dataset | Arm | Level | A mean MSE | A parent-mean MSE | Development mean MSE | Fitted-A mean MSE | Fitted-B mean MSE | Fitted-C mean MSE | Calibration mean MSE |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| openalex | P1_U1 | 16 | 0.094119198 | 0.085217948 | 0.13859765 | 0.09871087 | 0.12809433 | 0.10853966 | 0.1290775 |
| openalex | P1_U1 | 64 | 0.012747494 | 0.011947849 | 0.013197449 | 0.014642312 | 0.013189711 | 0.014460146 | 0.015361584 |
| openalex | P1_U4 | 16 | 0.029109957 | 0.024066466 | 0.14419602 | 0.03064124 | 0.13378383 | 0.11413847 | 0.13776917 |
| openalex | P1_U4 | 64 | 0.0083644659 | 0.0075798969 | 0.011050304 | 0.0092802771 | 0.011468039 | 0.011809876 | 0.012472727 |
| openalex | P1_U16 | 16 | 0.01222522 | 0.0096879927 | 0.19211309 | 0.012130766 | 0.17428122 | 0.16993216 | 0.17324776 |
| openalex | P1_U16 | 64 | 0.0061991025 | 0.0054264046 | 0.011651871 | 0.0071368592 | 0.012088444 | 0.012844716 | 0.01312317 |
| openalex | P4_U1 | 16 | 0.046505432 | 0.039778607 | 0.11783925 | 0.047707754 | 0.10638812 | 0.079954124 | 0.10731219 |
| openalex | P4_U1 | 64 | 0.0081958492 | 0.0074839403 | 0.0097077717 | 0.0091274086 | 0.010453213 | 0.010720283 | 0.010662209 |
| openalex | P4_U4 | 16 | 0.0023155879 | 0.0016361453 | 0.1252343 | 0.0023804476 | 0.12058243 | 0.088221976 | 0.11467344 |
| openalex | P4_U4 | 64 | 0.0023356473 | 0.0018959533 | 0.0084802422 | 0.0025058799 | 0.0079563178 | 0.0095486338 | 0.009563938 |
| openalex | P4_U16 | 16 | 0.00022493851 | 0.00014666009 | 0.13396714 | 0.0001863046 | 0.12603547 | 0.098624783 | 0.1161998 |
| openalex | P4_U16 | 64 | 0.00067847545 | 0.00049563265 | 0.010053625 | 0.00070630686 | 0.009900885 | 0.0096157225 | 0.011736393 |
| openalex | P16_U1 | 16 | 0.022460502 | 0.017894412 | 0.11960436 | 0.024387922 | 0.10293133 | 0.084231078 | 0.1115972 |
| openalex | P16_U1 | 64 | 0.0059581821 | 0.0052940879 | 0.0084496368 | 0.0066492398 | 0.009007536 | 0.0095112388 | 0.0095788131 |
| openalex | P16_U4 | 16 | 0.00018115268 | 0.00012291651 | 0.10856981 | 0.00014562058 | 0.091002746 | 0.078010194 | 0.10162322 |
| openalex | P16_U4 | 64 | 0.00065194912 | 0.00049242885 | 0.0074583439 | 0.00061091055 | 0.0081619991 | 0.0076072211 | 0.0081487665 |
| openalex | P16_U16 | 16 | 2.3778043e-06 | 1.5395292e-06 | 0.094760936 | 2.4605694e-06 | 0.082389581 | 0.06681304 | 0.091447468 |
| openalex | P16_U16 | 64 | 4.6114406e-05 | 3.1719e-05 | 0.0081012187 | 3.9973467e-05 | 0.0071608384 | 0.0079200404 | 0.0088947986 |
| monet | P1_U1 | 16 | 0.082075677 | 0.074710098 | 0.11853002 | 0.074404962 | 0.12452935 | 0.12491121 | 0.13171641 |
| monet | P1_U1 | 64 | 0.0070974309 | 0.0066858639 | 0.0073355087 | 0.0076864523 | 0.0072965522 | 0.0076252063 | 0.0071426969 |
| monet | P1_U4 | 16 | 0.016548788 | 0.013980953 | 0.098463351 | 0.016176713 | 0.097410561 | 0.10766708 | 0.11350835 |
| monet | P1_U4 | 64 | 0.0042052607 | 0.0037915603 | 0.0055178583 | 0.0053602531 | 0.0048933067 | 0.0053109654 | 0.005824782 |
| monet | P1_U16 | 16 | 0.0052418619 | 0.0042048503 | 0.12954915 | 0.0052406017 | 0.1363818 | 0.12896049 | 0.14317786 |
| monet | P1_U16 | 64 | 0.0028010602 | 0.0023892421 | 0.005219458 | 0.0031360722 | 0.0046678433 | 0.0050423972 | 0.0057255265 |
| monet | P4_U1 | 16 | 0.047074001 | 0.041937618 | 0.099370915 | 0.040739867 | 0.11104761 | 0.11009613 | 0.1180261 |
| monet | P4_U1 | 64 | 0.0051018779 | 0.0047518588 | 0.0057500189 | 0.0058656063 | 0.0053757121 | 0.005499552 | 0.0058378085 |
| monet | P4_U4 | 16 | 0.001366466 | 0.0011647594 | 0.087361995 | 0.0012776798 | 0.086993362 | 0.081609205 | 0.1096203 |
| monet | P4_U4 | 64 | 0.0011869839 | 0.0010338268 | 0.003746934 | 0.0010927101 | 0.0027622521 | 0.0029952945 | 0.0035825198 |
| monet | P4_U16 | 16 | 9.1654597e-05 | 7.5888893e-05 | 0.081000778 | 0.00011279519 | 0.084805939 | 0.087129975 | 0.096807949 |
| monet | P4_U16 | 64 | 0.0002366279 | 0.00019291053 | 0.0042953534 | 0.0002579538 | 0.0036367649 | 0.0045999921 | 0.0036331405 |
| monet | P16_U1 | 16 | 0.022778755 | 0.020010433 | 0.092215784 | 0.022862886 | 0.10647719 | 0.096831602 | 0.10754141 |
| monet | P16_U1 | 64 | 0.0037157447 | 0.0034222702 | 0.0046654644 | 0.0037622284 | 0.0043095646 | 0.0043997753 | 0.0046806895 |
| monet | P16_U4 | 16 | 0.00030217659 | 0.00026828691 | 0.077156402 | 0.00023714675 | 0.081074688 | 0.077670608 | 0.092587873 |
| monet | P16_U4 | 64 | 0.00042935937 | 0.00037463748 | 0.0030925006 | 0.00042730673 | 0.0033453894 | 0.0020964402 | 0.0028581111 |
| monet | P16_U16 | 16 | 8.8116004e-06 | 7.6907033e-06 | 0.062841953 | 9.422261e-06 | 0.06655502 | 0.059703031 | 0.073028246 |
| monet | P16_U16 | 64 | 2.9720119e-05 | 2.4715979e-05 | 0.0032921189 | 2.7324929e-05 | 0.0038081193 | 0.0026182024 | 0.0030966683 |

## Local precision under learned routing

The relative error is the mean error in the15 query-to-teacher-neighbor vectors divided by that query’s original teacher top15 radius. This is dimensionless; a median above1 means local vector error typically exceeds that radius. It does not directly determine B15, and neither route-correct strata nor original-conditioned reconstruction causally isolate a routing contribution.

| Dataset / refs | Arm | Development median relative error / teacher radius | Development p95 | Route-correct rows | Route-correct B15 % | Route-wrong rows | Route-wrong B15 % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| openalex / 2M | P1_U1 | 577.8462 | 11215.3902 | 2477 | 0.4575 | 1619 | 0.1853 |
| openalex / 2M | P1_U4 | 581.2349 | 11200.9557 | 2477 | 0.5571 | 1619 | 0.1771 |
| openalex / 2M | P1_U16 | 574.2625 | 11187.6371 | 2477 | 0.5356 | 1619 | 0.2059 |
| openalex / 2M | P4_U1 | 574.0823 | 11256.9122 | 2477 | 0.5787 | 1619 | 0.2882 |
| openalex / 2M | P4_U4 | 575.1916 | 11291.3959 | 2477 | 0.6917 | 1619 | 0.3088 |
| openalex / 2M | P4_U16 | 580.1848 | 11320.2006 | 2477 | 0.5975 | 1619 | 0.2512 |
| openalex / 2M | P16_U1 | 574.7789 | 11194.2423 | 2477 | 0.6675 | 1619 | 0.2635 |
| openalex / 2M | P16_U4 | 573.4243 | 11229.5625 | 2477 | 0.7724 | 1619 | 0.2306 |
| openalex / 2M | P16_U16 | 571.2516 | 11238.3637 | 2477 | 0.7321 | 1619 | 0.2800 |
| openalex / 4M | P1_U1 | 807.2346 | 15360.5376 | 2477 | 0.3203 | 1619 | 0.1318 |
| openalex / 4M | P1_U4 | 803.2965 | 15504.5819 | 2477 | 0.2987 | 1619 | 0.0988 |
| openalex / 4M | P1_U16 | 801.9510 | 15564.3024 | 2477 | 0.3472 | 1619 | 0.1194 |
| openalex / 4M | P4_U1 | 798.9721 | 15515.4051 | 2477 | 0.3822 | 1619 | 0.1318 |
| openalex / 4M | P4_U4 | 800.4396 | 15519.1393 | 2477 | 0.4279 | 1619 | 0.2100 |
| openalex / 4M | P4_U16 | 805.3528 | 15548.7399 | 2477 | 0.3284 | 1619 | 0.1318 |
| openalex / 4M | P16_U1 | 802.0111 | 15492.2902 | 2477 | 0.4118 | 1619 | 0.2018 |
| openalex / 4M | P16_U4 | 799.7543 | 15427.4563 | 2477 | 0.4199 | 1619 | 0.1318 |
| openalex / 4M | P16_U16 | 799.5778 | 15481.9631 | 2477 | 0.4091 | 1619 | 0.1647 |
| monet / 2M | P1_U1 | 1029.5627 | 86663.7969 | 2926 | 0.9501 | 1170 | 0.2735 |
| monet / 2M | P1_U4 | 1038.8303 | 86529.3845 | 2926 | 1.1324 | 1170 | 0.2963 |
| monet / 2M | P1_U16 | 1026.7219 | 86676.2499 | 2926 | 1.4445 | 1170 | 0.2678 |
| monet / 2M | P4_U1 | 1001.3797 | 86422.2254 | 2926 | 1.3579 | 1170 | 0.3248 |
| monet / 2M | P4_U4 | 993.8697 | 86417.5107 | 2926 | 1.7476 | 1170 | 0.4444 |
| monet / 2M | P4_U16 | 1000.5960 | 86648.2814 | 2926 | 2.0916 | 1170 | 0.5014 |
| monet / 2M | P16_U1 | 1007.7551 | 86537.6454 | 2926 | 1.3921 | 1170 | 0.3419 |
| monet / 2M | P16_U4 | 991.2439 | 86322.9088 | 2926 | 2.2784 | 1170 | 0.5641 |
| monet / 2M | P16_U16 | 986.2786 | 86411.9631 | 2926 | 2.4744 | 1170 | 0.5641 |
| monet / 4M | P1_U1 | 1442.4126 | 140514.3803 | 2926 | 0.5354 | 1170 | 0.1140 |
| monet / 4M | P1_U4 | 1466.9944 | 139917.1747 | 2926 | 0.6402 | 1170 | 0.1823 |
| monet / 4M | P1_U16 | 1422.1997 | 139843.4913 | 2926 | 0.8157 | 1170 | 0.2279 |
| monet / 4M | P4_U1 | 1387.2596 | 139579.5979 | 2926 | 0.7359 | 1170 | 0.1994 |
| monet / 4M | P4_U4 | 1389.7191 | 140235.5919 | 2926 | 1.1255 | 1170 | 0.2393 |
| monet / 4M | P4_U16 | 1382.4378 | 140672.4879 | 2926 | 1.1415 | 1170 | 0.2564 |
| monet / 4M | P16_U1 | 1395.3197 | 139886.7116 | 2926 | 0.7792 | 1170 | 0.2393 |
| monet / 4M | P16_U4 | 1366.1360 | 139135.0597 | 2926 | 1.2850 | 1170 | 0.4160 |
| monet / 4M | P16_U16 | 1371.2365 | 139590.4640 | 2926 | 1.2668 | 1170 | 0.3191 |

## Self-contained request measurements

Each package contains the frozen learned router, coordinate heads and frames; request placement uses no source-neighbor lookup. Caller canonical-embedding construction and shared NumPy/PyTorch/CUDA runtime are excluded from package bytes and timing. Timings are warmed RTX5090/CUDA measurements on the same64 calibration rows, three warmups and five passes. Reported times are medians; the raw pass timings and cold isolated-process measurements remain saved. Singleton and batch, reverse-order and duplicate witnesses must reproduce the saved product coordinates within registered tolerances.

| Dataset | Arm | Package bytes | Fine singleton ms | Fine batch64 ms / point |
| --- | --- | ---: | ---: | ---: |
| openalex | P1_U1 | 8,565,168 | 5.829 | 0.095 |
| openalex | P1_U4 | 8,565,168 | 6.533 | 0.103 |
| openalex | P1_U16 | 8,565,168 | 6.432 | 0.103 |
| openalex | P4_U1 | 34,216,368 | 6.673 | 0.106 |
| openalex | P4_U4 | 34,216,368 | 6.803 | 0.107 |
| openalex | P4_U16 | 34,216,368 | 6.590 | 0.104 |
| openalex | P16_U1 | 136,932,528 | 5.509 | 0.088 |
| openalex | P16_U4 | 136,932,528 | 7.149 | 0.117 |
| openalex | P16_U16 | 136,932,528 | 7.186 | 0.114 |
| monet | P1_U1 | 8,565,168 | 5.283 | 0.084 |
| monet | P1_U4 | 8,565,168 | 6.962 | 0.110 |
| monet | P1_U16 | 8,565,168 | 6.812 | 0.108 |
| monet | P4_U1 | 34,216,432 | 7.303 | 0.112 |
| monet | P4_U4 | 34,216,432 | 7.123 | 0.114 |
| monet | P4_U16 | 34,216,432 | 7.137 | 0.118 |
| monet | P16_U1 | 136,932,592 | 5.593 | 0.088 |
| monet | P16_U4 | 136,932,592 | 7.576 | 0.121 |
| monet | P16_U16 | 136,932,592 | 7.606 | 0.122 |
