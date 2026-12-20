# dferrite

Dataset-agnostic CNN pipeline to classify steel microstructures in SEM micrographs.

> Work in progress. Full documentation, results and reproduction steps will be added at the end of the project.

## Data and attribution

Development uses the **Ultrahigh Carbon Steel Micrographs** dataset (UHCSDB, NIST handle
[11256/940](http://hdl.handle.net/11256/940)), licensed under
[Creative Commons Attribution 3.0 United States (CC BY 3.0 US)](http://creativecommons.org/licenses/by/3.0/us/).
The data is **not** redistributed in this repository; `scripts/download_data.py` fetches it and
the data pipeline is listed in [docs/DATA.md](docs/DATA.md#reproduce).
See [docs/DATA.md](docs/DATA.md) for provenance and integrity details.

If you use this data, cite:

> B.L. DeCost, M.D. Hecht, T. Francis, Y.N. Picard, B.A. Webler & E.A. Holm,
> *UHCSDB (UltraHigh Carbon Steel micrograph DataBase): tools for exploring large heterogeneous
> microstructure datasets*. Integrating Materials and Manufacturing Innovation, 6(2):197–205, 2017.
> doi: [10.1007/s40192-017-0097-0](https://doi.org/10.1007/s40192-017-0097-0)

## Inference API

A FastAPI service serves the deployment model through ONNX Runtime, with confidence and
domain warnings: `GET /health` (public), `POST /predict` (raw image body, `X-API-Key`) and
`POST /demo/predict` (keyless, strict limits, for the web demo). The model is not in the
repository or the image: it is mounted at runtime or downloaded into memory from Azure Blob
Storage and checked by SHA-256. See [docs/API.md](docs/API.md), the
[model card](docs/MODEL_CARD.md), the deployment guide [docs/DEPLOY.md](docs/DEPLOY.md) and
the decisions in [docs/adr/](docs/adr/).

```bash
export DFERRITE_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
docker build -t dferrite-api .
docker run --rm -p 8000:8000 --read-only --tmpfs /tmp -e API_KEYS="$DFERRITE_API_KEY" \
  -v "$PWD/data/models/resnet18_logreg_v1:/models/resnet18_logreg_v1:ro" dferrite-api
```

## Future extensions

- **Domain-specific pretrained encoders (Phase 2, E8).** Compare the ImageNet weights with
  encoders pretrained on micrographs, such as MicroNet (NASA). This was optional in the Phase 2
  pre-registration and is out of the current scope; no MicroNet weights have been downloaded.
- **Recovering `sample_id` from the SEM data bar** for the 158 images excluded without one (see
  [docs/DATA.md](docs/DATA.md)).
- **Delta-ferrite dataset.** The pipeline only needs a manifest that follows the contract in
  [docs/DATA.md](docs/DATA.md).

## License

Code: [MIT](LICENSE). Data: CC BY 3.0 US, owned by its authors (see above).
