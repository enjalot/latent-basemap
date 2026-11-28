# Replace P4 interpolation with measured cost

Written November 07, 2026, 09:33 AM EST after the first complete P4 fits, before the longer P4 cells. Both full P4/U1 fits completed: 44.136/46.147 GPU-stage seconds, including 39.497/40.785 optimizer-loop seconds (OpenAlex/MONET). Use the slower loop cost; this replaces the initial interpolated estimate. No scientific settings or horizon change.

The complete18-fit ladder now forecasts **2.457 fitting-stage hours**, including completed fits, with **3.337 hours** as engineering allowance. Including the unchanged worst-width pair and all GPU-consumer allowances gives **5.560 total GPU-stage hours** before adaptive work, below8. Required pair comparison remains reserved. Numerical CPU planning remains24 hours under the40-hour hard ceiling. Actual live resource charges, rather than this forecast, govern admission. Continue every registered cell; write a new measured decision after the complete ladder before choosing an adaptive fit.
