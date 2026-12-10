# Amharic multiword training data

Extract the ZIP in Colab or Kaggle. Run the following in the extracted directory.

```python
from load_dataset import examples, motion_examples
text_pairs = [(r["amharic"], r["target_text"]) for r in examples("translation", "train")]
row, segments, valid = next(motion_examples("train"))
print(text_pairs[0], row["lexical_units"], segments.shape)
```

## Sentence translation

The 30 rows pair editorial Amharic sentences with published CESLR recording-level gloss strings. Each sentence occurs once across the three text splits. The 1,282 recording references identify repeated performances. The original recognition split and signer metadata accompany each reference. Our text splits hold out sentence groups; use the supplied split files directly. Repeating a sentence for every recording would overweight identical text. Several inputs and targets differ only in punctuation. Compare any fine-tuned model with a baseline that simply copies the input and strips punctuation.

The source strings retain published spelling and inflection. The Amharic inputs are editorial readings of those strings and await independent bilingual review. For example, the source uses an object suffix on “my sister” in the sentence about liking prayer; the input uses the subject form. One unmatched reference joins two sentence types and is recorded in annotation-review.jsonl. No frame-level sign boundaries or non-manual annotations are available for these sentences. Each lexical_motion_candidates entry is a zero-based motion row with an exactly matching dictionary label, or null. A matching spelling still needs contextual review.

Annotations come from ethio-artifical/CESLR, evaluation/slr_eval, revision bdfec3f853ee0d3359c4407bfc58e49be7dc000f. Recordings belong to the Continuous Ethiopia Sign Language Dataset, Yehalem Anteneh, DOI 10.5281/zenodo.10800699. The repository license accompanies the archive. The Zenodo files require access. This package includes their public annotation references only.

## Multiword motion practice

165 authored Amharic commands use four verbs, compatible nouns, and optional time expressions. Every lexical unit maps to a labeled HaMeR segment. Phrases such as ባቡር ጣቢያ retain one motion reference. All time variants of a noun–verb pair share one split. Individual signs and recordings can recur across splits. This split measures composition of familiar signs, not performance on unseen signers. The ordered segments follow the authored Amharic prompt. Sentence-level EthSL order, transitions, timing and facial grammar require continuous signing examples.

The included NPZ contains 1,611 lexical segments from the local collection. Each segment is resampled to 72 steps. Its 387 features follow the existing word model layout: 17 body points × 3, two hands × 21 points × 3, two hands × 15 MANO quaternions × 4, then 30 face points × 3. Face point IDs are in face_ids. Metadata gives source clip, part, first source frame (one-based), frame count and FPS. The loader returns separate segments and a per-value validity mask. Mask missing values in the loss and compute movement losses within each segment. Boundary jumps have no recorded target. Use the translation files for text supervision and the motion-practice files for the lexical motion task.
