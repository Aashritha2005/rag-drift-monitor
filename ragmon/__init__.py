"""ragmon - a drift and quality monitor for a retrieval-augmented assistant.

Two questions, one tool:

  drift    Is the traffic arriving now different from the traffic the system
           was tuned and evaluated on?
  compare  Did a change make the system worse, and is the change bigger than
           noise?

Neither question is answered by a single threshold on a single number, so
every check here reports its sample size, its effect size and, where a test
exists, a p-value, and the verdict is assembled from all of them with a
false-discovery-rate correction.
"""

__version__ = "0.1.0"
