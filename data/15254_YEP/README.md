#### Yeast Epigenome Project Dowloads
---

All the files in this directory follow a naming convention.

- file names start with sampleID that is unique to the sample.
- `xxx` below is a placeholder for the sampleID.
- MEME and FIMO output files can vary based on success/failure of the respective tool within our analysis pipeline.

Each sample in YEP share a set of feature files which can be downloaded individually from the download page on the website.
You can re-create heatmaps, composites and other plots from the input files using below tools from our lab.

- [exo](https://pypi.org/project/exo/)
- [scriptmanager](https://github.com/CEGRcode/scriptmanager)

**Peak Calling**

[`ChExMix`](https://github.com/seqcode/chexmix) is used for peak calling. The reported peaks are then filtered using a `blacklist` to generate `chexmix_filtered_peaks.bed`.

|File Name | Description |
|----|-----|
|xxx_chexmix_allevents.tabular| All events reported by ChExMix [more info](https://github.com/seqcode/chexmix#output-files)|
|xxx_chexmix_peaks.bed| Peaks reported by ChExMix with a q-value cutoff of 0.01|
|xxx_chexmix_filtered_peaks.bed| Peaks after blacklist filtering|
|xxx_filtered.bam| Deduplicated BAM file for the sample|


**Motif analysis**

MEME is used for motif discovery and FIMO is used to report occurrences of these motifs across the genome. Reported FIMO sites are filtered using the `blacklist` regions. For each reported motif, a fourcolor sequence plot, Heatmap and composite is provided at FIMO sites. Motif logos can be generated from `xxx_MEME_Motifs.txt` file using the `meme2images` utility from the `MEME-suite`

|File Name | Input File (if available) | Description |
|----|-----|-----|
|xxx_MEME_Motifs.txt| - | MEME's txt output |
|xxx_FIMO_Motifs| - | FIMO's txt output |
|xxx_Motif_1_Heatmap.png| xxx_Motif_1_bound.bed | Heatmap for the first reported Motif |
|xxx_Motif_1_composite.png| xxx_Motif_1_bound.bed | Composite for the first reported Motif |
|xxx_Motif_1_fourcolor.png| xxx_Motif_1_FourColor.bed | Four color sequence plot for the first reported motif |
|xxx_Motif_2_Heatmap.png| xxx_Motif_2_bound.bed | Heatmap for the second reported Motif |
|xxx_Motif_2_composite.png| xxx_Motif_2_bound.bed | Composite for the second reported Motif |
|xxx_Motif_2_fourcolor.png| xxx_Motif_2_FourColor.bed | Four color sequence plot for the second reported motif |
|xxx_Motif_3_Heatmap.png| xxx_Motif_3_bound.bed | Heatmap for the third reported Motif |
|xxx_Motif_3_composite.png| xxx_Motif_3_bound.bed | Composite for the third reported Motif |
|xxx_Motif_3_fourcolor.png| xxx_Motif_3_FourColor.bed | Four color sequence plot for the third reported motif |


**Heatmaps & Composites**

|File Name |  Input File (if available) | Description |
|----|-----|-----|
|xxx_ARS_Heatmap.png|-| ARS heatmap as shown on the website|
|xxx_AllGenes_Colorbar.png|-| AllGenes colorbar as shown on the website|
|xxx_AllGenes_Heatmap.png|-|AllGenes heatmap as shown on the website|
|xxx_BoundGenes_Colorbar.png|xxx_GENEMID_Bound.bed| BoundGenes Colorbar as shown on the website|
|xxx_BoundGenes_Heatmap.png|xxx_GENEMID_Bound.bed|BoundGenes heatmap as shown on the website|
|xxx_CENTROMERE_Heatmap.png|-|CENTROMERE heatmap as shown on the website|
|xxx_LTR_Colorbar.png|-| LTR regions Colorbar as shown on the website|
|xxx_LTR_Heatmap.png|-|LTR heatmap as shown on the website|
|xxx_Promoter_Composite.png|xxx_Promoter_Sorted.bed| Promoter region Composite for ChExMix analysis|
|xxx_Promoter_Heatmap.png|xxx_Promoter_Sorted.bed|Promoter region heatmap for ChExMix analysis|
|xxx_Promoter_Sorted.bed|xxx_Promoter_Bound.bed| Total tag sorted Promoter_Bound regions|
|xxx_RNAPol2_Colorbar.png|xxx_RNAPol2_Bound.bed| RNAPol2 colorbar as shown on the website|
|xxx_RNAPol2_Heatmap.png|xxx_RNAPol2_Bound.bed|RNAPol2 heatmap as shown on the website|
|xxx_RNAPol3_Colorbar.png|-|RNAPol3 colorbar as shown on the website|
|xxx_RNAPol3_Heatmap.png|-|RNAPol3 heatmap as shown on the website|
|xxx_TES_Composite.png|xxx_TES_Bound.bed|TES composite for ChExMix analysis|
|xxx_TES_Heatmap.png|xxx_TES_Bound.bed|TES heatmap for ChExMix analysis|
|xxx_TES_Sorted.bed|xxx_TES_Bound.bed|Upstream to downstream sorted TES_Bound regions|
|xxx_TSS_Composite.png|xxx_TSS_Bound.bed|TSS composite for ChExMix analysis|
|xxx_TSS_Heatmap.png|xxx_TSS_Bound.bed|TSS heatmap for ChExMix analysis|
|xxx_TSS_Sorted.bed|xxx_TSS_Bound.bed|Upstream to downstream sorted TSS_Bound regions|
|xxx_X-ELEMENT_Heatmap.png|-|X-element heatmap as shown on the website|

**Subsector analysis**

|File Name |  Input File (if available) | Description |
|----|-----|-----|
|xxx_Subsector_Bed.bed||used to create the Bound features Heatmap for the Subsector section.|
|xxx_Subsector_RankOrder.txt||contains a list of IDs that was used to sort the above bed file.|
|xxx_Subsector_RegionCounts.txt||contains the count of genes in each Subsector reported by the analysis.|
|xxx_EnrichedFeatures_Colorbar.png|xxx_EnrichedFeatures_Bound.bed| Subsector colorbar for enriched features|
|xxx_EnrichedFeatures_Heatmap.png|xxx_EnrichedFeatures_Bound.bed|Subsector Heatmap for the enriched features|
|xxx_EnrichedPromoter_Composite.png|xxx_EnrichedPromoter_Bound.bed|Subsector Promoter region Composite|
|xxx_EnrichedPromoter_Heatmap.png|xxx_EnrichedPromoter_Bound.bed|Subsector Promoter Heatmap|
|xxx_EnrichedTES_Composite.png|xxx_EnrichedTES_Bound.bed|Subsector TES region Composite|
|xxx_EnrichedTES_Heatmap.png|xxx_EnrichedTES_Bound.bed|Subsector TES region Composite|
|xxx_EnrichedTSS_Composite.png|xxx_EnrichedTSS_Bound.bed|Subsector TSS region Composite|
|xxx_EnrichedTSS_Heatmap.png|xxx_EnrichedTSS_Bound.bed|Subsector TSS region Composite|
