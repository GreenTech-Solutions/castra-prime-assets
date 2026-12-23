> Players: the description, downloads and discussion are on the [mod portal page](https://mods.factorio.com/mod/castra-prime-assets).

# Castra Prime Assets

Source of the `castra-prime-assets` mod for Factorio 2.1 and Space Age. It holds the graphics of [Castra Prime](https://github.com/GreenTech-Solutions/castra-prime) and has no prototypes or scripts. Castra Prime requires it and loads every file by path (`__castra-prime-assets__/graphics/...`).

## Origin

erronius split these graphics out of [Bartz24/castra](https://github.com/Bartz24/castra) for Castra Prime. The history up to `36899f2` (tag `v1.1.0`) comes from [pauldennis2/castra-prime-assets](https://github.com/pauldennis2/castra-prime-assets). The files match release 1.1.0 on the portal.

## Layout

| Path | What |
| --- | --- |
| `graphics/entity/` | Military belts, splitter and underground belt, wall, combat roboport, jammer radar, hydrogen sulfide vent, millerite and gunpowder sprites with their remnants. The `.lua` files next to some sprites hold their size and shift for `util.sprite_load` |
| `graphics/atom-forge/`, `graphics/fusion-reactor/` | Machine sprites by Hurricane |
| `graphics/equipment/` | Energy shield MK3 sprite |
| `graphics/icons/` | Item, fluid, technology, shortcut and starmap icons |
| `graphics/planet/` | Castra's surface and normal map, drawn under space platforms. Made by `tools/planet-map/generate.py` |
| `graphics/technology/` | Technology icons |
| `graphics/terrain/` | Terrain texture |
| `thumbnail.png` | Mod thumbnail: the starmap planet icon with an Assets label |
| `tools/portal/` | Mod portal page (`description.md`) and the script that publishes it |

Do not rename or move a file without changing Castra Prime in the same release: Castra Prime fails to load when a path is missing.

## Checks and releases

Checks and releases run through [factorio-mod-tools](https://github.com/GreenTech-Solutions/factorio-mod-tools) (`.github/workflows/release.yml`). Run `factorio-mod-check` locally before a pull request. A pull request with a release-triggering commit needs a `changes/<name>.<type>` fragment or the `no-notes` label (details in the factorio-mod-tools README). The release workflow writes the version and `changelog.txt`, so do not edit them by hand. There is no load job: the mod holds only graphics.

`tools/portal/details.sh` sets the portal page from `info.json` and `tools/portal/description.md`. Run it with `gh workflow run portal.yml`, or locally with `--dry-run` to print the fields.

## License

[GPLv3](./LICENSE), the license of the original Castra. The enemy research shortcut icon comes from Google Material Design under the Apache License 2.0.

## Credits

- [Bartz24](https://github.com/Bartz24), the author of the original Castra and most of the graphics
- [Hurricane](https://mods.factorio.com/user/Hurricane046) for the atom forge and fusion reactor, with changes by Bartz24
- [Gencris](https://mods.factorio.com/user/Gencris) for the higher resolution technology and item icons
- Google Material Design for the enemy research shortcut icon
- erronius ([pauldennis2](https://github.com/pauldennis2)), who split the assets out for Castra Prime
