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

## License

Code: [MIT](LICENSE). Data: CC BY 3.0 US, owned by its authors (see above).
