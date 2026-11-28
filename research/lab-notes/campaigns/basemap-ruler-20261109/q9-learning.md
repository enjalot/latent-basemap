# Q9: a third level from centroids, against the uniform leaf grid

**Why.** Hunt-lab calls the uniform leaf grid its weak part, and needs a third level above about 2M items (F4's scale step: a median 121K members per 150-level container at OpenAlex's 18.27M).

**Setup.** Inside each 150-level e-means container (F4's centroids), two leaf sets over the same members:
- **Centroid leaves.**
  - A member's leaf is its nearest of the 262K layer centroids, within its container.
  - A leaf of more than 150 members is split by spherical k-means into ceil(n / 150) parts.
  - Leaves under 20 members are merged into the nearest remaining leaf by mean vector.
- **Grid leaves.** Hunt-lab's rule on the members' net3 positions: the smallest uniform grid over the container's box whose mean occupied leaf holds at most 74 members.
- **Scores.** 1,000 sampled members per container as queries; truth is each one's exact 15 nearest among the container's members.
  - The share of the true 15 in the same leaf.
  - The share in the same or an adjacent leaf. Adjacent means among the leaf's 26 nearest leaves by the mean net3 position of their members, for both leaf sets, to match a grid's touching cells.
- **Populations.**
  - 4M references, all 150 containers.
  - The largest allowed population (OpenAlex 18.27M, MONET 19M): 10 containers spanning sizes, with members placed with exact lookup at net3 positions.

**Result** (means over containers):

| Population | Leaves | Same leaf | Same or adjacent | Leaf size, median | Members in leaves > 300 | Largest leaf | Leaves per container |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenAlex 4M (3.6K–46K members) | centroid | 36.0 | 58.2 | 75 | 1.3% | 1,384 | 330 |
| | grid | 58.5 | 79.1 | 4 | 74.2% | 16,467 | 373 |
| OpenAlex 18.27M (16K–210K) | centroid | 34.0 | 51.8 | 73 | 2.8% | 541 | 1,480 |
| | grid | 55.1 | 73.5 | 4 | 77.6% | 24,443 | 1,633 |
| MONET 4M (11K–78K) | centroid | 42.0 | 68.4 | 60 | 0.2% | 440 | 412 |
| | grid | 78.4 | 90.5 | 3 | 83.1% | 18,715 | 365 |
| MONET 19M (52K–369K) | centroid | 40.9 | 64.2 | 77 | 0.1% | 404 | 1,688 |
| | grid | 69.2 | 88.4 | 3 | 86.1% | 23,799 | 1,446 |

**What it shows.**
- **The grid's higher share comes from clumping, not from better leaves.**
  - On net3 positions, three quarters or more of members fall in a few leaves of thousands (the largest leaf is 10K to 24K), and the median leaf holds 3 or 4 members.
  - A leaf that holds most of a container holds most of each member's neighbors trivially. That leaf would be another container, not a leaf.
  - This is Q7's evenness finding at the leaf level.
- **Centroid leaves have the size the world wants and keep it at scale.**
  - The median is 60 to 77 members, and almost no member is in a leaf over 300. The largest is 404 to 1,384, from dwarfs merged into one neighbor.
  - This holds from 4M to 19M, with 1,500 to 1,700 leaves per large container.
  - They keep 34 to 42% of the true 15 in the member's own leaf and 52 to 68% in it or an adjacent one.
- **A fair comparison needs an even interior.** A uniform grid on net3 positions is not a usable third level as it stands. The like-for-like test is the grid on a refined interior (Q6's 200-epoch refinement brings members in leaves over 300 to 7 to 12% at 4M), against centroid leaves. That was not run here.
- **For hunt-lab.**
  - Centroid leaves need no positions and no grid search.
  - They follow the layer the global design already has (a member's leaf is its nearest layer centroid), and they scale to any population.
  - A leaf's position for drawing can be its members' mean position, and adjacency comes from those positions.

**Cost.** CPU about 1 core-hour at 4M. The large-population runs took 3 GPU-minutes per dataset (assigning the population to 150 containers and searching members' nearest layer centroids) and 2 minutes of placement.

**Assets.**
- `gsv:/data2/latent-basemap-research/ruler-20261109/f/q9/{openalex,monet}-{4m,big}.json`.
- Code: `experiments/ruler_20261109/q9.py`.
