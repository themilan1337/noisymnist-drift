# NoisyMNIST with drifting noise: first results

Kamilya Mukh and Milan Gorislavets, 9 November 2026. Code and every saved run: https://github.com/themilan1337/noisymnist-drift

## What we did

I wrote up what Milan ran. He rebuilt the NoisyMNIST setup from the Oak Lab post of 13 July 2026 on a laptop CPU. The network has 256 hidden ReLU units, not 10,000, and sees 60,000 samples in one pass. We added drift: the noise rate of every pixel wanders slowly over time.

Three learners were compared. SGD and Adam each had their step size tuned on a separate seed. The third is a per-weight meta-descent that Milan wrote. It is our own guess at taking IDBD to a network. It is not NetworkIDBD, because the post gives no equations for it.

## What the chart shows

Lower is better. Predicting zero for everything scores about 0.1. With drifting noise, Adam ends lowest at 0.050, our meta-descent at 0.075 and SGD at 0.127. With no drift, Adam is lowest again at 0.065, against 0.090 for SGD and 0.101 for meta-descent. These are means over 3 seeds.

SGD's seeds differ a lot in both streams, and meta-descent's differ a lot without drift. So "meta-descent beats SGD under drift" is a hint, not a result. Averaging the last three evaluation points instead of the last one gives the same order: Adam, then meta-descent, then SGD.

![Held-out error against training samples](fig_curves.png)

## What did not match the post

In the post's Figure 8, only the centre weights grow. In our weight maps the centre is never the strongest region. The share of hidden units with an input weight above 0.0002 is, for the centre 28x28 against the rest and with no drift: SGD 0.42 against 0.70, Adam 0.71 against 0.99, meta-descent 0.39 against 0.55. SGD does spread over all inputs, as in Figure 7. Our meta-descent did not give the centre-only picture. Either it is not NetworkIDBD, or the network is too small, or our measure differs. We do not know which.

## What we have not done

We have not implemented the method of the paper "Meta-descent normalization in continual learning" that Professor Sutton sent. We have not used 10,000 hidden units, and we have only 3 seeds. The interactive weight-map viewer is not built yet. The static weight maps are in the repository as `results/fig_weight_maps.png`.
