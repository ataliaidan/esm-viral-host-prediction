# Possible Interpretation of Selected Pipeline Results for H1N1 HA Sequences

The following section provides a possible interpretation of selected results obtained from running the pipeline on H1N1 hemagglutinin (HA) sequences collected from human and swine hosts. The analysis is based on the t-SNE visualizations of mean-pooled ESM-2-derived sequence embeddings and on the chronological future-generalization results.

## Combined t-SNE Visualization

![Combined t-SNE](figures/tsne_combined_perplexity_50.png)

In the combined t-SNE visualization (tsne_combined_perplexity_50.png), a clearer division into clusters distinguishing between human and swine hosts appears to emerge, particularly as time progresses. The embedding space suggests that HA sequences are structured not only by host, but also by sampling year.

Within each host group, samples from the same year tend to cluster together, while they are further apart from those of previous or later years. Furthermore, within each host group, clusters corresponding to nearby years generally lie closer to each other than those from distant years. 

Overall, the combined t-SNE plot suggests that the ESM-2-derived embeddings capture both host-associated and year-associated sequence variation. These patterns may support the strategy of training classifiers in a chronological manner. 

## Year-Specific t-SNE Visualization

![Year-specific t-SNE](figures/tsne_year_grid_perplexity_50.png)

The year-specific t-SNE visualization (tsne_year_grid_perplexity_50.png) provides a more detailed view of the host-specific structure within each year. When examining each year separately, there appears to be an increasing separation over time between HA sequences collected from human and swine hosts, with some exceptions, particularly around 2019 and 2020.

This trend aligns with a possible evolutionary scenario in which H1N1 virus evolution is largely independent within human and swine populations, with occasional instances of cross-species transition. Indeed, H1N1 viruses are capable of sustained swine-to-swine as well as human-to-human transmission.

In 2008, the separation between human and swine sequences appears relatively clear. However, in 2009, 2010, and 2011, increased overlap between human and swine sequences can be observed. This pattern is likely influenced by the 2009 H1N1 pandemic, during which a novel H1N1 influenza A virus (IAV) of swine origin began rapidly circulating within the human population. As a result, human-labeled sequences from this period may still have carried HA features that were more similar to swine-origin H1N1 viruses than to previously circulating human seasonal H1N1 viruses.

The partial overlap observed in the years immediately following 2009 may therefore reflect the transition period during which the pandemic H1N1 lineage became established in the human population. This could explain why the distinction between human and swine hosts appears less clear in the embedding space during 2009–2011 compared with later years.

## Chronological Future-Generalization Results

The chronological evaluation results are summarized below. For readability, the table includes only the overall accuracy and host-specific accuracies, with values rounded to three decimal places. The full unrounded table, including weighted F1 and macro F1 scores, is available in [`future_generalization_summary.csv`](results/future_generalization_summary.csv).

| Trained on | Tested on | Accuracy | Human accuracy | Swine accuracy |
|:---:|:---:|:---:|:---:|:---:|
| 2008 | 2009 | 0.178 | 0.126 | 0.941 |
| 2009 | 2010 | 0.899 | 0.996 | 0.513 |
| 2010 | 2011 | 0.834 | 0.877 | 0.716 |
| 2011 | 2012 | 0.932 | 0.966 | 0.852 |
| 2012 | 2013 | 0.962 | 0.984 | 0.887 |
| 2013 | 2014 | 0.933 | 0.987 | 0.813 |
| 2014 | 2015 | 0.954 | 0.968 | 0.909 |
| 2015 | 2016 | 0.963 | 0.993 | 0.861 |
| 2016 | 2017 | 0.970 | 0.999 | 0.892 |
| 2017 | 2018 | 0.974 | 0.991 | 0.860 |
| 2018 | 2019 | 0.978 | 0.998 | 0.815 |
| 2019 | 2020 | 0.942 | 0.995 | 0.730 |
| 2020 | 2021 | 0.835 | 0.784 | 0.899 |
| 2021 | 2022 | 0.982 | 0.982 | 0.985 |
| 2022 | 2023 | 0.997 | 0.999 | 0.957 |

The chronological classifiers trained on H1N1 HA sequences generally achieved high accuracy for both human and swine hosts, especially for classifiers whose current training year was 2010, and more consistently from 2011 onwards (future_generalization_summary.csv). Because the training setup included a 20% historical buffer when previous-year data were available, each classifier was trained primarily on sequences from the current training year, supplemented by a subset of sequences from earlier years.

The classifiers whose current training year was 2008 or 2009 showed a notable difference in accuracy between the two host classes. This agrees with the year-specific t-SNE visualization, which showed partial overlap during 2009-2011 between the ESM-2-derived embeddings of HA sequences collected from human and swine hosts. As discussed above, this can be explained by the emergence of the 2009 H1N1 pandemic virus of swine origin. This novel reassortant strain may have introduced new features that made it difficult for the classifier trained on pre-pandemic HA sequences to distinguish between human- and swine-associated patterns.

In addition, as noted above, the t-SNE visualization showed increasing separation between the hosts as the years progressed, with some exceptions, particularly around 2019 and 2020. This trend is also reflected in the chronological evaluation results, where classifiers whose current training year was 2019 or 2020 showed more pronounced differences in host-specific accuracy.

## Overall Interpretation and Limitations

Taken together, the t-SNE visualizations and chronological evaluation results suggest that the chronological classifiers capture biologically meaningful host-associated and temporal patterns in H1N1 HA sequences. Overall, the classifiers were generally able to learn HA sequence patterns that generalized well to the following year. The reduced performance around 2009 is consistent with the emergence of the swine-origin 2009 H1N1 pandemic virus. The more pronounced host-specific performance differences observed for classifiers whose current training year was 2019 or 2020 may be related to occasional cross-species transmission events.

It should be noted, however, that changes in host-specific accuracy may also be influenced by other factors, including host-specific viral evolution and sampling-related variation, such as differences in the composition of yearly datasets. Therefore, these interpretations should be considered hypotheses rather than definitive conclusions.