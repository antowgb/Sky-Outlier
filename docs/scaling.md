# Resource Ceilings & Scaling Roadmap

I kept this project small on purpose: it runs on one computer, on the CPU, with a frozen DINOv2 model. Here is what that limits, and what I would do with more resources. None of it is built yet, and I don't know how much each step would gain.

This is about version 1.1.0 (`catalog.json` schema 1.3.0).

## Where it stops today

- **CPU only.** A run takes at most 500 targets and compares them with each other by exact search in memory, so the cost grows fast with the batch size.
- **Speed and memory.** On a Ryzen 7, one cutout takes 100 ms (median) and 135 ms (p95), without the download or the catalogue queries. Peak memory on the control set is 0.97 GiB.
- **One scale.** Images are read at 0.262 arcsec per pixel. Two or three scales went over my 150 ms budget and did not help with lenses.
- **Large index.** The IVF-SQ8 index exists and is tested, but `sky-outlier run` does not use it yet.
- **Catalogues.** Only the top 50 are checked by default, and only where a compact peak stands 5 sigma above the background. SIMBAD was down during my last live runs.

## With a GPU

I would first find out why strong lenses are missed, with lenses and non-lenses of the same size and brightness. Then I would compare other backbones, try fine-tuning or adapters, run larger batches and test more scales.

## With more data, storage and API access

- Check more than the top 50, against more catalogues.
- Index a whole survey. From the array shapes alone, IVF-SQ8 codes are about 98 GB per million cutouts, and the cached float32 embeddings about 393 GB.
- Keep a history of labels. Today each run only uses the labels that match its own cutouts.

## With a product and operations loop

- Recalibrate the thresholds as labels come in, against a fixed validation set.
- Alert when something drifts: scores, masked images, abstentions or catalogue availability.
- Pin the DINOv2 weights, schedule runs, retry failed queries and connect the output to a pipeline.

## Still to be measured

These are guesses until I test them:

- **Cost and latency:** time and memory of a full 500-target run, and whether a GPU actually makes each cutout cheaper.
- **False positives:** I don't know the rate. It needs an expert to review the top candidates.
- **Detection:** whether another backbone or fine-tuning ranks anomalies better, on a larger test set.
- **Scale:** whether IVF-SQ8 keeps its recall on a much larger index.
- **Feedback:** whether more labels remove artifacts without hiding real objects.
