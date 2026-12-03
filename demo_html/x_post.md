# Draft X posts

## Single post (under 280 characters)
Can a robot learn from play the way toddlers do? A memory model of children's toy choices (E-Z) picks what a simulated arm reaches for. With an embedding memory of its own reaches, it touches 63% of toys vs 29% without, 81% by the 10th visit. Demo + code: [link]

## Thread version
1/ Toddlers don't play with toys at random: they return to a few favourites, and memory shapes which. Our E-Z memory model captures that. What happens if a robot arm plays the same way?

2/ E-Z picks which of 32 toys a simulated MuJoCo arm reaches for, using real children's session lengths and play rates. The arm sees each toy with 2 cm noise and must get within 1 cm.

3/ The arm stores what its own reaches produced (where it touched, whether it did) in a learned embedding memory. Result on held-out sessions: 63% touched with memory vs 29% without, rising to 81% by the 10th visit to a toy.

4/ Memory trained on E-Z play learns faster: 28% after 3 training sessions vs 14% for random play (50% vs 37% after 75). Frequent toys carve deeper "valleys" in the embedding (r = 0.80 vs 0.21).

5/ Caveats: simulated vision, a touch reveals the exact position, reaching only, 2 seeds; on the arm itself E-Z vs random training is close (63% vs 60%). Demos and code: [link]. The E-Z model itself is under review; please reach out by email for its code.
