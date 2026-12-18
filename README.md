# Boreas Forecast for Home Assistant

Boreas Forecast is a self-learning heating forecast. It learns how much electricity your heating uses as the outdoor temperature changes, and forecasts it for every quarter-hour of your weather forecast. Along the way it learns your house's heating balance point, heat loss per degree, thermal delay, how long sun on its roof and walls takes to warm it and, with a heat output meter, your heat pump's expected COP. **It does not control your heating.**

<!-- ha-marketplace:exclude-start -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="custom_components/boreas_forecast/brand/dark_icon.png">
  <img alt="Boreas Forecast icon" src="custom_components/boreas_forecast/brand/icon.png" width="128">
</picture>
<!-- ha-marketplace:exclude-end -->

Boreas is the Greek god of the cold north wind. It pairs with [Helios Forecast](https://github.com/ReikanYsora/Helios-Forecast), which forecasts solar production, and [Metis Planner](https://github.com/Sopsy/ha-metis-planner) reads both to plan a home battery.

## Install

You need Home Assistant **2026.12 or later**, a weather entity with an hourly forecast, such as Met.no, and a heating electricity meter or a whole-house power sensor.

<!-- ha-marketplace:exclude-start -->
[![Open in Home Assistant Marketplace](https://my.home-assistant.io/badges/marketplace_repository.svg)](https://my.home-assistant.io/redirect/marketplace_repository/?owner=Sopsy&repository=ha-boreas-forecast&category=integration)

Open the badge above, or go to **Settings → Marketplace → Add from link** and enter `https://github.com/Sopsy/ha-boreas-forecast`. Connect GitHub if prompted and install Boreas Forecast.
<!-- ha-marketplace:exclude-end -->

1. After installing in Marketplace, open **Settings → Devices & services → Add integration** and choose **Boreas Forecast**.
2. Select the weather entity and at least one heating source. Use **Reconfigure** on the integration entry to change them later.

## Configuration

| Input | Notes |
|---|---|
| Weather forecast | Required. A local weather entity with an hourly forecast; setup only offers and accepts those. The heating forecast reaches as far as its hourly forecast, usually two days or more. Its wind speed, when it reports one, lets Boreas learn how wind raises heating. |
| Outdoor temperature | Optional, recommended. A local sensor in `°C`, `°F` or `K`. It measures the current quarter better than the weather entity, and its long-term statistics are more accurate than the weather archive for the past. |
| Heating electricity meter | Cumulative `Wh`, `kWh` or `MWh` used by the heating, including resistive backup. |
| Household power | Total household demand in `W` or `kW`, including electric heating. Used only without a heating electricity meter. Do not use net grid power. |
| Space heating heat output | Cumulative heat delivered to the heating system, as many heat pumps report. Needs the heating electricity meter. |
| Hot water heat output | Cumulative heat delivered to hot water. Add it when the heating electricity meter also covers hot water. |
| External heat power | Thermal output of a fireplace or other non-electric heater in `W` or `kW`, zero when idle. Readings within ±50 W count as idle. |
| Solar irradiance | Instantaneous local `W/m²`. Improves the sunshine estimate, and its long-term statistics fill in past sunshine. |
| Live solar power | Instantaneous solar production in `W` or `kW`. Calibrates the sunshine estimate when there is no irradiance sensor, and its long-term statistics fill in past sunshine. |
| Forecast attribute | Off by default. Adds the forecast to the power sensors as a `forecast` attribute for dashboard cards. Metis Planner and automations use the **Get heating forecast** action instead, so leave it off unless a card needs it: the attribute changes every quarter-hour and is sent to every open dashboard. |

Household power, External heat power and Live solar power have an **Invert** switch. Leave it off unless the sensor uses the opposite sign.

Cumulative meters can report up to three hours apart: the energy between two readings is spread evenly over the quarter-hours in between, so hourly meters work. Frequent reports are more accurate, and the measured Heating power needs a report at least every 20 minutes.

### What Boreas learns from

Boreas uses the most direct measurement you configure:

- **Heat output and heating electricity:** Boreas learns heat demand from the heat output, and the COP from heat output divided by electricity in 2 K bands of outdoor temperature. The electricity forecast is heat demand divided by the COP at the forecast temperature. This captures a heat pump's falling COP on cold days, which a meter for electricity alone cannot separate from heat loss. With a hot water meter, Boreas learns separate COPs for space heating and hot water, which needs a higher supply temperature, and only space heating's share of the electricity is reported as heating.
- **Heating electricity meter:** Boreas learns heating electricity per quarter-hour slot and day type, and how it changes with the weather.
- **Household power:** heating is the part of household demand that follows the weather. Boreas separates it from everything else with its own usage pattern, so the forecast is only the weather-driven part.

### Learning from existing history

Like Helios Forecast, Boreas reads the hourly long-term statistics Home Assistant already keeps, so it doesn't have to wait for weeks of data. After Home Assistant starts, Boreas reads up to two years of hourly statistics for Outdoor temperature, the heating source, the heat output meters, External heat power, Solar irradiance and Live solar power, once for each configuration of these inputs. It only fills in values the learned history lacks, so after you change one of them, Boreas fills its values back in from statistics.

Weather entities keep no history, so Boreas fills in the past sunshine and wind, and the outdoor temperature without a sensor, from the free [Open-Meteo](https://open-meteo.com/) weather archive. It asks once for each configuration, for the same two years at Home Assistant's location rounded to about 10 km; nothing else is sent. Sunshine comes from Solar irradiance first, then Live solar power, then the archive's measured irradiance. Sun learning needs many sunny hours while the house is heated, so this lets it start from two winters instead of the weeks since install. If the archive can't be reached, Boreas learns from statistics alone and asks again at the next start.

Statistics need Recorder and inputs with a state class: `measurement` for power and temperature, `total` or `total_increasing` for meters. Without an Outdoor temperature sensor they also need the archive for the temperature. If none of the hours is usable, a repair issue says so and Boreas tries again at the next start. Boreas only reads statistics; it never writes them. Hours with a negative meter change, such as a replaced meter, are skipped.

## Sensors

| Sensor | Default entity | Description |
|---|---|---|
| Heating power | `sensor.boreas_forecast_heating_power` | Heating electricity right now in `W`: measured over the last 15 minutes with a heating meter, or estimated by the model. With Household power only, it is an estimate: its changes are reliable, but its level can be several percent low. Air conditioning counts as heating. |
| Heat demand | `sensor.boreas_forecast_heat_demand` | With heat output: heat delivered to space heating right now. |
| External heat forecast | `sensor.boreas_forecast_external_heat_forecast` | With External heat power: current thermal output. Its forecast follows similar earlier burns. |
| Heating balance point | `sensor.boreas_forecast_heating_balance_point` | Diagnostic. The outdoor temperature where heating starts. Once the history has a day of hours both warmer and colder than it, it is learned from where heating starts. With heat output and a winter-only history, it is `estimated` from where heat output would fade to nothing; otherwise it stays `unknown` and the forecast uses 18 °C. `validated` tells whether it forecast the last two weeks at least as well as heating from 18 °C; `data_days` counts days of usable data. |
| Heat loss per degree | `sensor.boreas_forecast_heat_loss_per_degree` | Diagnostic, with heat output. Heat demand in `W/K` below the balance point in the usual wind of heating weather, `mean_wind_speed`. The attributes split it into `immediate_w_per_k` and `delayed_w_per_k`, both in calm weather, and `wind_w_per_k`, which the usual wind adds. `solar_gain` lists, for the east, south and west walls, the watts the sun saves in full sun on that wall at sun elevations from 0° to 45°: low values at low elevations mean shading by trees or buildings, and at high elevations by eaves. `stored_solar_gain` lists, for the roof and the east, south and west walls, the watts that full sun on it saves later, as the heat its mass soaks up reaches the rooms over the sun delay. |
| Heating electricity per degree | `sensor.boreas_forecast_heating_electricity_per_degree` | Diagnostic, without heat output. The same for heating electricity, averaged over the heating season, plus `cold_w_per_k`: what a heat pump's falling COP adds on average. |
| Thermal delay | `sensor.boreas_forecast_thermal_delay` | Diagnostic. The time constant in hours of the delayed part of heating, from a few hours for a light timber house to days for a heavy concrete one or underfloor heating. `delayed_share` is that part's share of heating in percent, and `average_lag` how many hours heating lags the outdoor temperature on average: the delay times the share. `sun_delay` is how many hours sun heat on the roof and walls takes on average to reach the rooms, or 0 while the sun saves heating only as it shines. |
| Expected COP | `sensor.boreas_forecast_expected_cop` | Diagnostic, with heat output. The COP the learned curve expects at the current outdoor temperature, with `at_minus_15_c`, `at_minus_7_c`, `at_2_c` and `at_7_c` to compare with the datasheet, and `hot_water` with a hot water meter. It is the system COP: resistive backup and defrost count whenever the heat output meter includes them, so in cold weather it can be well below a datasheet's compressor COP. A measured COP well below it can point to defrost trouble, a wrong heating curve or a blocked filter. |

The model sensors are `unknown` until there is enough data: the balance point and delay need two weeks of hourly weather rows. With **Forecast attribute** on, the three power sensors carry their own `forecast`, which is kept out of Recorder. Sensors that no longer apply after a change of inputs, such as Heat demand without heat output, are removed.

### Example automation

Run the dishwasher's delayed start only when the next six hours need little heating:

```yaml
triggers:
  - trigger: time
    at: "21:00:00"
actions:
  - action: boreas_forecast.get_forecast
    response_variable: boreas
  - variables:
      next_six_hours: "{{ boreas.forecast[:24] | map(attribute='watts') | list }}"
  - condition: template
    value_template: "{{ next_six_hours | count == 24 and next_six_hours | average < 1500 }}"
  - action: switch.turn_on
    target:
      entity_id: switch.dishwasher_delayed_start
```

### Data contract

The **Get heating forecast** action returns one row per quarter-hour in local time, from the start of the current quarter to the end of the hourly weather forecast:

```yaml
action: boreas_forecast.get_forecast
response_variable: boreas
```

```json
{"forecast": [{"datetime": "2026-12-07T08:30:00+02:00", "watts": 1234.5, "p10": 980.0, "p90": 1710.0, "heat_watts": 3650.0, "external_watts": 0.0}]}
```

- `watts` is the heating electricity forecast, as Heating power.
- `p10` and `p90` are its 10th and 90th percentile. They are `null` until two weeks of forecasts have been scored, and always with Household power only.
- `heat_watts` is heat demand, with heat output configured, and `external_watts` is the external heat forecast, with External heat power configured.
- `config_entry_id` is optional, as there is only one entry. It matches Helios Forecast's action, so a planner can read both the same way.

The `forecast` attribute, when enabled, has `datetime` and `watts` only. Metis Planner's **Heating forecast** input takes Heating power and reads the action through it: it learns household demand without heating, then adds this forecast back. Any other planner can do the same.

## How the forecast works

- **Weather response:** heating is linear in the degrees below the balance point. It has an immediate part, from the current temperature, and a delayed part, from the temperature smoothed over the thermal delay. Without heat output, electricity also rises faster from 10 K below the balance point, as a heat pump's COP falls in the cold; with heat output, the learned COP does this. Cooling starts at 22 °C. Wind raises heating in proportion to the degrees below the balance point; where the wind is unknown, in older statistics or the forecast, the usual wind of heating weather stands in. The response is learned from hourly means, within each local hour, day type and 8-week block, so seasons, lighting and holidays don't look like heating. Hours with the fireplace burning, and the hour after, are left out. Coefficients are shrunk until there is enough data, and colder or windier weather can never reduce heating.
- **Sun:** sunshine saves a fixed amount of heat once the house needs heating, both on the ground and through windows. From the sun's direction and elevation at Home Assistant's location, for every quarter-hour, Boreas works out how much sun falls on walls facing east, south and west, and learns each wall's gain at sun elevations of 0, 5, 10, 15, 20, 30 and 45°, linear between them. So west windows save heat in the afternoon and not in the morning, and trees or buildings that shade the low sun, or eaves that shade the high sun, are learned as they are. A window facing between two walls gets some of both. Gains never add heat, and where the history has few sunny hours at an elevation, a wall's gain follows its neighbouring elevations. When the weather forecast has no cloud data, the recent average sunshine for that time of day is used.
- **Stored sun heat:** sun through windows warms the rooms at once, but sun on the roof and walls first heats their mass: a dark concrete wall can reach 60 °C in the sun and still be 40 °C at night. Boreas learns a gain for the roof and for each wall that reaches the rooms through two smoothing stages, so little arrives at once and most of it hours later, then fades. The sun delay, the average hours this takes, is learned for the house, from a few hours for a light facade to two days for a heavy one. The forecast carries on the heat of the last days' sun, so a sunny afternoon also lowers the evening and night forecast. Like the other sun terms, stored heat never adds heating.
- **Forecast temperatures:** hourly forecast values are interpolated to each quarter-hour. Boreas learns from the local sensor but forecasts with the weather forecast, and the two often differ by a degree or two, more at some times of day. It tracks how much warmer the sensor reads than the forecast for each hour of the day, weighting the last week most, and moves forecast temperatures by that once it has about a day of data.
- **Balance point and delay:** once a day, Boreas tries balance points from 8 to 20 °C and delays from 0 to 168 hours, and picks the pair that best explains the history without its last two weeks, with stored sun heat at a 12-hour delay so the sun isn't taken for a slower house. It then narrows the delay down to the hour, so light and heavy houses each get their own; a delay must explain the history clearly better than none. Once the history has 100 hours of sunshine, the sun delay is picked from 0 to 48 hours and narrowed down the same way, and must also explain the history clearly better than none; the delay is then narrowed again with it. A balance point needs a day of hours on both sides of it. Otherwise, such as with a winter-only history, heat output still shows it: the daily pattern only moves heat between hours, so the heat the weather explains must reach zero at the balance point, and Boreas picks the one where it does. Without heat output, 18 °C is used and the sensor stays `unknown`, as heating electricity also covers hot water and standby. When the history can't tell pairs apart, the one nearest 18 °C wins. The previous choices stay unless others explain the history clearly better. They are validated if they forecast the last two weeks at least as well as heating from 18 °C without delay, and replaced by that simple model if they forecast them more than 5% worse. Gaps of up to a day in the temperature history are bridged along a straight line.
- **Beyond the temperatures seen:** the heating line continues into colder weather, so a record cold snap still raises the forecast. Without heat output, the rise from the falling COP continues along its last slope. Cooling and sunshine terms stay within the temperatures seen, ±5 °C. The COP continues to fall below the coldest band seen, along the slope through all bands, but never below 1, so the forecast is never below direct electric heating.
- **COP:** it is relearned every quarter-hour from all hours with heat output, in 2 K bands of outdoor temperature, each at the mean temperature of its hours. A band counts from its first hour: it starts from the line through all bands and follows its own hours as they add up, so a new cold record corrects the curve at once. Recent hours count most, halving every two weeks, so the curve follows changes such as a new heating curve.
- **Fireplace:** Boreas learns how much External heat reduces heating, in the same quarter-hour and over the next half hour, and forecasts the rest of a burn from similar earlier ones.
- **Range:** Boreas remembers what it forecast for a quarter-hour at seven lead times, from the current quarter to two days ahead, and compares each with the heating measured later. The 10th and 90th percentile of the last two weeks of these errors at each lead give `p10` and `p90`; quarters between two lead times use the longer one. The errors are scaled by the forecast plus its mean, so the range widens on cold days with more heating and narrows in mild weather. With heat output, it scores space heating's share of the electricity, as published. The range covers the weather forecast's own errors, which grow with the lead time, as well as the model's.
- **History:** quarter-hour readings are kept for eight weeks, then averaged into hourly means kept for two years, and saved hourly. Changing the heating meter or household power starts a new history; changing other inputs only clears what was measured with them.

## Updates and troubleshooting

- **Refreshes:** the forecast refreshes every five minutes. Complete quarter-hours are learned between refreshes; a meter that reports late gets up to three hours before its quarter is learned without it.
- **No forecast:** check that the weather entity provides an hourly forecast (`weather.get_forecasts`), and look for `Hourly forecast from ... failed` under **Settings → System → Logs**. Without a heating meter, the forecast starts once the weather response is learned, after about eight hours of data or straight away from statistics. With heat output, it starts once the COP is known.
- **Balance point stays unknown:** it needs two weeks of hourly rows with a temperature, measured while the fireplace was off, and hours warmer than it or heat output. If `validated` turns false or the value disappears, the last two weeks disagreed with the learned value, which happens after changes to the house or the heating.
- **Repairs:** Boreas raises a repair issue under **Settings → System → Repairs** when an input entity no longer exists, and when it found no usable statistics. Choose a replacement with **Reconfigure**.
- **No statistics were read:** without an Outdoor temperature sensor, Boreas needs the Open-Meteo archive for past temperatures; look for `Could not read past weather from Open-Meteo` in the logs. Check that the sensors have a state class and appear under **Developer tools → Statistics**.
- **Heat pump COP looks too low:** if the heating electricity meter also covers hot water, add the hot water heat output, or the COP mixes hot water's higher supply temperature in.
- **Reporting a problem:** choose **Download diagnostics** from the integration menu and attach it to a [GitHub issue](https://github.com/Sopsy/ha-boreas-forecast/issues). It includes statuses and model maturity, not input IDs, readings or forecasts.

## Known limitations

- **Household power only:** the forecast is the weather-driven part of demand. Heating that doesn't change with the weather stays in the household's own pattern, so the level can be several percent low.
- **Air conditioning** counts as heating, as cooling is learned from the same demand.
- **One heating system:** an entry learns one heating meter. Systems with separate meters need a meter that sums them.
- **Range:** it needs two weeks of measured heating before it is published, and starts again when the heating meter or the heat output meters change. Household power only has no range, as heating is not measured on its own there. Each quarter's percentiles hold for that quarter; adding up `p90` over a day overstates the day's total.
- **Thermal model:** heating is linear below the balance point, with one thermal delay. Night setbacks and heating schedules are learned as part of the daily pattern, not as a thermostat model. Without heat output, heat loss and the falling COP can't be fully told apart, so `immediate_w_per_k` and `cold_w_per_k` trade off; their sum is reliable.
- **Windows:** solar gain is learned for east, south and west walls; a north-facing window only counts through the sunshine on the ground. The gains need sunny hours while the house is heated, mostly in spring and autumn, so they settle over a season; the archive backfill shortens that.
- **Stored sun heat:** the roof and all walls share one sun delay. As they see the same sun, their gains can trade off; their sum is reliable. Sun through windows that a heavy floor stores is learned partly as instant and partly as stored. Stored heat only reduces heating: while cooling, the sun still counts in the same hour only.
- **Past weather:** the Open-Meteo archive is a few days behind and describes an area of about 10 km, so its sunshine and wind are less exact than local sensors.

## Remove

1. Remove Heating power from automations and from Metis Planner's Heating forecast input.
2. Delete the Boreas Forecast entry under **Settings → Devices & services**. This removes its entities and learned history. The input entities and their statistics stay.
3. Uninstall Boreas Forecast in Marketplace and restart Home Assistant.

<!-- ha-marketplace:exclude-start -->
## Development

- [Model](custom_components/boreas_forecast/model.py): routine, weather response, balance point and delay search, COP curve and forecast.
- [Quarters](custom_components/boreas_forecast/quarters.py): live power and cumulative meters become complete UTC quarter-hours.
- [Weather](custom_components/boreas_forecast/weather.py): local temperature takes precedence for observations and the current quarter, then the hourly forecast, moved by the learned sensor offset. Sunshine is clear sky × sun elevation, calibrated by irradiance or solar power.
- [Statistics](custom_components/boreas_forecast/statistics.py): reads hourly long-term statistics through the Recorder executor.
- [Archive](custom_components/boreas_forecast/archive.py): reads past hourly weather from the Open-Meteo archive.
- [Fireplace](custom_components/boreas_forecast/heat_source.py): learns how external heat reduces heating and continues a burn.
- [Spread](custom_components/boreas_forecast/spread.py): scores earlier forecasts against measured heating for the published range.
- The brand images are drawn by [scripts/render_brand.py](scripts/render_brand.py), which also writes [docs/boreas-forecast-logo.svg](docs/boreas-forecast-logo.svg).

### Tests and releases

Use Python 3.14. Run the local checks from the repository root:

```text
python -m pip install -r requirements-test.txt
ruff check custom_components tests scripts
ruff format --check custom_components tests scripts
python -m mypy
python -m coverage run -m pytest
python scripts/check_coverage.py
```

CI uses strict `mypy` and requires 100% config-flow line coverage and more than 95% in each integration module. It also runs weekly to catch new hassfest and HACS rules, and Dependabot updates the pinned actions.

After CI passes, publish a GitHub release matching the [manifest version](custom_components/boreas_forecast/manifest.json).
<!-- ha-marketplace:exclude-end -->

## License

MIT. Helios Forecast inspired the idea of learning from long-term statistics and the forecast action; no code is shared with it.
