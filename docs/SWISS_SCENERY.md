# Swiss scenery on Windows

This BeamNG.Earth development branch includes the Swiss scenery from the national add-on. The launcher enables it for that server session, along with the European road details it uses. [Download the branch ZIP](https://github.com/wyo-backroads/BeamNG.Earth/archive/refs/heads/swiss-scenery.zip)

1. Close BeamNG.drive and any running BeamNG.Earth server. If the standalone Swiss pilot is active in BeamNG.drive, disable it in the game's mod manager to avoid duplicate props at the pilot locations.
2. Extract the ZIP to its own folder. Open that folder and double-click **`Swiss-scenery.bat`**.
3. Let the first-run setup finish and accept the prompt to replace the existing BeamNG.Earth mod if it appears. Setup uses 64-bit Python 3.10 or newer. If Windows needs Python, install Python 3.12 for Windows (64-bit), select **Add python.exe to PATH**, and run the batch file again. [Download Python](https://www.python.org/downloads/windows/)
4. Leave the server window open. Start BeamNG.drive and open **Freeroam → BeamNG.Earth**. In the BeamNG.Earth settings, make sure **World → Highway signs** is enabled.

## Places to visit

Open the world map with **M** to navigate to these areas.

- **A9 Martigny-Fully, exit 21.** Start northwest of `46.119844, 7.068097` and drive southeast to see the advance signs and exit.
- **Fully.** Follow the ramp toward Avenue de Fully near `46.11283, 7.07787` for junction direction signs.
- **Evionnaz.** Look along the west verge of the A9 near `46.17832, 7.02638` for the transparent noise wall.
- **Crans-Montana.** Drive the streets around Crans and nearby villages to see Swiss building details and blue town entry signs.

The server styles eligible mapped buildings and retaining walls throughout Switzerland. Exit signs, gantries, and intersection and roundabout signs are generated from available road and destination data. Noise walls use mapped barriers or are inferred alongside eligible motorway segments near clusters of homes. The branch also includes mapped fallback placements for exit 21 and the Evionnaz wall.

Road and interchange data are © OpenStreetMap contributors. Swiss place names come from the GeoNames Switzerland extract, licensed CC BY 4.0. [OpenStreetMap attribution](https://www.openstreetmap.org/copyright) · [GeoNames extract](https://download.geonames.org/export/dump/CH.zip) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
