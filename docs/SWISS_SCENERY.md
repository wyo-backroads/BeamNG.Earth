# Swiss scenery on Windows

This BeamNG.Earth development branch includes the Swiss scenery from the national add-on. The launcher enables it for that server session, along with the European road details it uses. [Download the branch ZIP](https://github.com/wyo-backroads/BeamNG.Earth/archive/refs/heads/swiss-scenery.zip)

1. Close BeamNG.drive and any running BeamNG.Earth server. If the standalone Swiss pilot is active in BeamNG.drive, disable it in the game's mod manager to avoid duplicate props at the pilot locations.
2. Extract the ZIP to its own folder. Open that folder and double-click **`Swiss-scenery.bat`**.
3. Let the first-run setup finish and accept the prompt to replace the existing BeamNG.Earth mod if it appears. Setup uses 64-bit Python 3.10 or newer. If Windows needs Python, install Python 3.12 for Windows (64-bit), select **Add python.exe to PATH**, and run the batch file again. [Download Python](https://www.python.org/downloads/windows/)
4. Leave the server window open. Start BeamNG.drive and open **Freeroam → BeamNG.Earth**. In the BeamNG.Earth settings, make sure **World → Highway signs** is enabled.

## Building heights

The server loads rebuilt swisstopo roof and height data near Lavey-les-Bains and Sierre as part of a normal launch. Elsewhere in Switzerland it uses mapped heights and its usual estimates. The bundle retains the published Liechtenstein records from the shared feed.

Pull or re-extract the updated branch and start `Swiss-scenery.bat` as usual. The server regenerates Swiss building meshes when it first needs them, including when stale cache reuse is enabled. It can use your existing download cache.

Try the A9 at `46.20375, 7.01267` near Lavey-les-Bains. The bundled data derives from swissBUILDINGS3D 3.0 Beta and uses the January 2026 swissBOUNDARIES3D border for Liechtenstein. © swisstopo. [Building data](https://www.swisstopo.admin.ch/en/landscape-model-swissbuildings3d-3-0-beta) · [Boundary data](https://www.swisstopo.admin.ch/en/landscape-model-swissboundaries3d) · [Terms of use](https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices)

## Places to visit

Open the world map with **M** to navigate to these areas.

- **A9 Martigny-Fully, exit 21.** Start northwest of `46.119844, 7.068097` and drive southeast to see the advance signs and exit.
- **Fully.** Follow the ramp toward Avenue de Fully near `46.11283, 7.07787` for junction direction signs.
- **Evionnaz.** Look along the west verge of the A9 near `46.17832, 7.02638` for the transparent noise wall.
- **Crans-Montana.** Drive the streets around Crans and nearby villages to see Swiss building details and blue town entry signs.

The server styles eligible mapped buildings and retaining walls throughout Switzerland. Exit signs, gantries, and intersection and roundabout signs are generated from available road and destination data. Noise walls use mapped barriers or are inferred alongside eligible motorway segments near clusters of homes. The branch also includes mapped fallback placements for exit 21 and the Evionnaz wall.

Road and interchange data are © OpenStreetMap contributors. Swiss place names come from the GeoNames Switzerland extract, licensed CC BY 4.0. [OpenStreetMap attribution](https://www.openstreetmap.org/copyright) · [GeoNames extract](https://download.geonames.org/export/dump/CH.zip) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
