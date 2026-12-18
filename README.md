# Boreas Forecast for Home Assistant

Boreas Forecast tells you how much electricity your heating is going to use, for every 15 minutes as far ahead as your weather forecast reaches (up to 14 days). It learns from your own meters and the weather, so the forecast fits your house: how quickly it cools down, how much the sun and the wind matter, how your heat pump copes with the cold, and when you usually light the fireplace.

**Boreas only forecasts. It never controls your heating.**

<!-- ha-marketplace:exclude-start -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="custom_components/boreas_forecast/brand/dark_icon.png">
  <img alt="Boreas Forecast icon" src="custom_components/boreas_forecast/brand/icon.png" width="128">
</picture>
<!-- ha-marketplace:exclude-end -->

Everything runs inside Home Assistant, from your own entities. The only thing Boreas fetches from the internet is past weather from the free Open-Meteo archive (see [Privacy](#privacy)).

Boreas Forecast follows the rules of the **Platinum** tier, the highest, of Home Assistant's [integration quality scale](https://developers.home-assistant.io/docs/core/integration-quality-scale/).

Boreas is the Greek god of the cold north wind. It pairs with [Helios Forecast](https://github.com/ReikanYsora/Helios-Forecast), which forecasts solar production, and [Metis Planner](https://github.com/Sopsy/ha-metis-planner), which reads both to plan a home battery.

## What you can do with it

- **Know tomorrow's heating in advance.** *Heating energy tomorrow* tells you how many kWh the heating will need, to compare with tomorrow's electricity prices or solar forecast.
- **Run big loads when heating is low.** Start the dishwasher, charge the car or fill a home battery when the heating needs little. [Metis Planner](https://github.com/Sopsy/ha-metis-planner) reads the forecast for you.
- **Stay under a power limit.** *Peak heating power next 24 h* shows the highest 15 minutes of heating ahead and when they come, for grid tariffs that charge by peak power.
- **Keep an eye on your heat pump.** Compare *Measured COP* with the *Expected COP* for the weather. A measured COP well below the expected one can point to defrost trouble, a wrong heating curve or a blocked filter.
- **Check that your heat pump is big enough.** *Design heat load* is the heat your house needs through the coldest day you expect.
- **Get to know your house.** See how much heat it loses per degree, how slowly it follows the outdoor temperature, and how much the sun saves.
- **Plan the fireplace.** See how much heat is still stored in a masonry heater, and tell Boreas when you plan to light it.

## What you need

- Home Assistant **2026.12 or later**.
- A **weather entity with an hourly forecast**, such as Met.no.
- One way to measure the heating:
  - a **heating electricity meter**, an energy sensor that counts what the heating uses (best), or
  - a **household power** sensor, the whole house's power use in W or kW.

Recommended:

- A local **outdoor temperature** sensor.
- **Recorder**, which is on by default, with inputs that have a state class. Boreas then learns from their history on the first day instead of waiting for weeks.

### What works with Boreas

| Works with | Notes |
|---|---|
| Heat pumps | Any kind. If yours reports the heat it delivers, add that too: it unlocks COP, heat demand and heat loss, and forecasts cold days better. |
| Other electric heating | Electric radiators, underfloor heating or an electric boiler, as long as a meter measures them or your household power includes them. |
| Air conditioning | Counted as heating; Boreas learns cooling from the same meter. |
| Fireplaces and masonry heaters | With a sensor of their heat output in W or kW, such as the estimate the heater's controller calculates from its core temperature. |
| Weather integrations | Any weather entity with an hourly forecast. Met.no is a good default. Forecasts that switch to 3- or 6-hour steps later on work too. |
| Units | Meters in any energy unit, such as kWh, MWh, MJ or GJ. Temperatures in °C, °F or K. Wind in any wind speed unit. |

| Doesn't work | What to do instead |
|---|---|
| Net grid power as Household power | It drops when solar panels export, so heating can't be told apart. Use the house's total consumption. |
| Weather entities without an hourly forecast | Setup doesn't offer them. Pick another weather integration. |
| Two heating systems on separate meters | One Boreas entry learns one meter. Add the meters up first, for example with a sensor group helper set to Sum. |
| More than one Boreas entry | Only one entry can be set up. |

## Installation

<!-- ha-marketplace:exclude-start -->
[![Open in Home Assistant Marketplace](https://my.home-assistant.io/badges/marketplace_repository.svg)](https://my.home-assistant.io/redirect/marketplace_repository/?owner=Sopsy&repository=ha-boreas-forecast&category=integration)

Open the badge above, or go to **Settings → Marketplace → Add from link** and enter `https://github.com/Sopsy/ha-boreas-forecast`. Connect GitHub if prompted and install Boreas Forecast.
<!-- ha-marketplace:exclude-end -->

1. After installing in Marketplace, go to **Settings → Devices & services → Add integration** and choose **Boreas Forecast**.
2. Choose your weather entity, at least one heating source, and any optional inputs you have. [Setup options](#setup-options) explains each one.
3. Select **Submit**. Boreas adds a **Boreas Forecast** device with its sensors and starts learning. Most sensors stay `unknown` for a while; [The first days](#the-first-days) tells you how long.

## Setup options

Only **Weather forecast** and one heating source are required. Everything else makes the forecast better.

#### Weather and temperature

| Option | What to choose |
|---|---|
| Weather forecast | Required. A weather entity with an hourly forecast. The heating forecast reaches as far as its hourly forecast does (up to 14 days), usually two days or more. |
| Outdoor temperature | Optional, recommended. A local outdoor temperature sensor. It knows the current temperature better than the weather service, and its history is more accurate than the weather archive. |
| Wind speed | Optional. A local wind sensor, such as an anemometer on the roof. Boreas then learns how wind raises heating from it instead of the weather service's wind. It may read lower than the forecast, if sheltered, or higher, if mounted high, so Boreas learns how the two compare and scales the forecast wind to match. |
| Design temperature | Optional, −60 to 20 °C. The coldest outdoor temperature your heating should be sized for, such as your area's design temperature. Leave it empty and Boreas uses the coldest hour it has seen. Only the design sensors use it. |
| Forecast attribute | Off by default. Adds the forecast to the power sensors as a `forecast` attribute, for dashboard cards. Leave it off unless a card needs it: it changes every 15 minutes and is sent to every open dashboard. Automations and planners use the [Get heating forecast](#get-heating-forecast) action instead. |

Setting or changing **Design temperature** restarts the coldest-hour record from your value, which also helps after a faulty reading. Clearing it restarts the record from the current outdoor temperature. Colder hours after that lower it.

#### Heating

Choose at least one.

| Option | What to choose |
|---|---|
| Heating electricity meter | A meter of the energy the heating uses, including any resistive backup. Hourly and coarse meters work too, and give a measured Heating power when reporting within two hours. |
| Household power | The whole house's power use in W or kW, including the electric heating. Used only without a heating electricity meter. Don't use net grid power. |

#### Heat pump

| Option | What to choose |
|---|---|
| Space heating heat output | A meter of the heat delivered to the heating, as many heat pumps report. Needs the heating electricity meter. |
| Hot water heat output | A meter of the heat delivered to hot water. Add it when the heating electricity meter also covers hot water, so hot water isn't forecast as heating. |

#### Fireplace and sunshine

| Option | What to choose |
|---|---|
| External heat power | The heat output of a fireplace, masonry heater or other non-electric heater, in W or kW. It doesn't need to read zero when the heater is cold, and its scale needn't be exact. See [The fireplace](#the-fireplace). |
| Solar irradiance | A local sunlight sensor in W/m². Improves the sunshine estimate. |
| Live solar power | Your solar panels' measured production in W or kW (forecast sensors are excluded). Calibrates the sunshine estimate when you have no irradiance sensor. |

Household power, External heat power and Live solar power each have an **Invert** switch. Turn it on only if the sensor is negative when it should be positive.

### Which heating source should I pick?

| What you have | What to set | What you get |
|---|---|---|
| A heat pump that reports both its electricity and the heat it delivers | Heating electricity meter and Space heating heat output, plus Hot water heat output if the electricity meter also covers hot water | The best forecast on cold days, plus heat demand, COP, heat loss and design heat load. |
| A meter for the heating's electricity | Heating electricity meter | The forecast, measured heating power, today's heating energy, and how accurate the forecast has been. |
| Only the whole house's power | Household power | A forecast of the part of your use that follows the weather. Heating isn't measured on its own, so there's no measured heating power and no forecast range. |

### Changing the setup later

Open **Settings → Devices & services**, find Boreas Forecast and choose **Reconfigure** from its menu. All the options above can be changed there; Boreas has no separate options dialog.

- Changing the **heating electricity meter** or **household power** starts a new history.
- Changing any other input clears only what was measured with it. Boreas then fills it back in from Home Assistant's history and the weather archive.
- Sensors that no longer apply, such as Heat demand after removing the heat output meter, are removed.

## The first days

Boreas doesn't have to start from zero. Once Home Assistant has started, it reads what Home Assistant already kept:

- up to two years of **long-term statistics** of your inputs,
- the **recent history** Recorder keeps of every sensor, 10 days by default, in 15-minute detail, so sensors without statistics count too,
- past **sunshine, wind and temperatures** from the [Open-Meteo](https://open-meteo.com/) archive, where your sensors have no history.

So with enough history, much of the list below is ready on the first day. Boreas only learns from hours that have your heating source, and Space heating heat output if you set it, so the shorter of their histories decides how far back it learns. Without history, expect roughly:

| After about | Ready |
|---|---|
| Once your meters give a live rate | Measured Heating power and Heat demand, once the meters report within two hours. |
| 8 hours with required inputs | The forecast, Forecast deviation (once a quarter finishes after a forecast), and the estimated Heating power, Heat demand, Solar saving and Expected COP. |
| 2 days | Forecast error, Forecast bias and Forecast skill, which compare forecasts made a day ahead with what happened. |
| 8 days | Heating balance point, Thermal lag, Thermal time constant, Sun heat delay and Effective outdoor temperature. |
| 2 weeks | Heat loss per degree and Design heat load, once the weather has varied enough. The forecast range (`p10` and `p90`) also appears, as it needs two weeks of checked forecasts. |
| 2–3 weeks of firings | The fireplace habit. |
| 5 weeks | *Validated* learning status. |
| A heating season | How much sun each wall gets. Two winters of archive weather shorten this. |

**Learning status** shows how far Boreas has come: *Collecting data*, then *Learning heat loss, balance point and lag*, then *Learned*, and finally *Validated*, once the learned model forecasts the last two weeks at least as well as a simple one. The check holds those two weeks back and learns from the weeks before them, so it takes about five weeks of history.

### Privacy

- **Open-Meteo:** Boreas asks the archive at `archive-api.open-meteo.com` once for each set of inputs, for the past two years at your Home Assistant location rounded to about 10 km. Nothing else is sent. If the archive can't be reached, Boreas still learns, just more slowly (see [Troubleshooting](#troubleshooting)).
- **Statistics:** Boreas only reads your history. It never writes statistics.
- **Diagnostics:** the diagnostics file leaves out your entity IDs, readings and forecasts.

## Sensors and controls

All entities belong to one **Boreas Forecast** device. Boreas only adds the sensors your inputs support.

### Sensors

| Sensor | Entity | What it tells you |
|---|---|---|
| Heating power | `sensor.boreas_forecast_heating_power` | What the heating uses right now, in W. Measured when your heating meter reports often enough, otherwise the model's estimate (`measured` tells which). With Household power only it is always an estimate. |
| Heat demand | `sensor.boreas_forecast_heat_demand` | *With heat output.* The heat going into space heating right now, in W (`measured` tells whether it comes from the meter or the model). |
| External heat forecast | `sensor.boreas_forecast_external_heat_forecast` | *With External heat power.* The fireplace's current reading. Its attributes show what Boreas learned: heat still stored, next expected firing, chance of a firing each day, usual firing time and more. |
| Heating energy today | `sensor.boreas_forecast_heating_energy_today` | *With a heating meter.* Today's heating in kWh: measured so far, plus the forecast for the rest of the day. |
| Heating energy tomorrow | `sensor.boreas_forecast_heating_energy_tomorrow` | Tomorrow's forecast in kWh. `unknown` while the weather forecast doesn't reach the end of tomorrow. |
| Peak heating power next 24 h | `sensor.boreas_forecast_peak_heating_power_next_24_h` | The highest 15 minutes of heating in the next 24 hours, in W, and when they start. |
| Solar saving | `sensor.boreas_forecast_solar_saving` | How much heating the sun saves right now, in W. 0 while the house needs no heating. |
| Solar saving today | `sensor.boreas_forecast_solar_saving_today` | What the sun saves today in kWh, with tomorrow's saving as an attribute. |
| Effective outdoor temperature | `sensor.boreas_forecast_effective_outdoor_temperature` | The outdoor temperature as your house feels it. A heavy house reacts slowly, so its curve is flatter than the real temperature. |
| Measured COP | `sensor.boreas_forecast_measured_cop` | *With heat output.* Heat out per electricity in over the last 24 hours, with the last 7, 30 and 365 days as attributes. |

### Diagnostic sensors

These describe your house and how well Boreas has learned it.

| Sensor | Entity | What it tells you |
|---|---|---|
| Heating balance point | `sensor.boreas_forecast_heating_balance_point` | The outdoor temperature where your house starts to need heat. Until it is learned, the forecast assumes 18 °C. |
| Heat loss per degree | `sensor.boreas_forecast_heat_loss_per_degree` | *With heat output.* How much more heat the house needs for each degree colder, in W/K. The attributes show what the wind adds and how much sun each wall gets. |
| Heating electricity per degree | `sensor.boreas_forecast_heating_electricity_per_degree` | *Without heat output.* The same, as heating electricity. |
| Thermal lag | `sensor.boreas_forecast_thermal_lag` | How many hours your heating lags behind the outdoor temperature, on average. |
| Thermal time constant | `sensor.boreas_forecast_thermal_time_constant` | How slowly the slow part of your house reacts: a few hours for a light timber house, days for a heavy concrete one or underfloor heating. |
| Sun heat delay | `sensor.boreas_forecast_sun_heat_delay` | How long sun on the roof and walls takes to warm the rooms, on average. 0 if the sun only helps while it shines. |
| Design heat load | `sensor.boreas_forecast_design_heat_load` | *With heat output.* The average heat your house needs through a day at the design temperature, without sun, in W. Compare it with your heat pump's output. |
| Design heating power | `sensor.boreas_forecast_design_heating_power` | *Without heat output.* The same, as heating electricity. |
| Design temperature | `sensor.boreas_forecast_design_temperature` | The temperature the design sensors use: the coldest hour seen, or your setting. |
| Expected COP | `sensor.boreas_forecast_expected_cop` | *With heat output.* The COP Boreas expects at the current outdoor temperature, with the values at −15, −7, 2 and 7 °C to compare with your datasheet. It is the whole system's COP, including backup heat and defrost, so in the cold it can be well below the datasheet. |
| Learning status | `sensor.boreas_forecast_learning_status` | How far learning has come; see [The first days](#the-first-days). |
| Forecast error | `sensor.boreas_forecast_forecast_error` | *With a heating meter.* How far hourly forecasts made 24 hours earlier were off over up to two weeks, as a percentage of measured energy. The `daily_error` attribute is usually a fairer measure, as a cycling heat pump makes hourly errors look large. |
| Forecast bias | `sensor.boreas_forecast_forecast_bias` | *With a heating meter.* Measured minus day-ahead forecast heating energy over up to two weeks, as a percentage of measured energy. Positive means heating used more than forecast; near 0 is best. |
| Forecast skill | `sensor.boreas_forecast_forecast_skill` | *With a heating meter.* How much smaller the day-ahead hourly error is than simply repeating the same hour from a day earlier, in percent over up to two weeks. Above 0 beats that baseline; higher is better. |
| Forecast deviation | `sensor.boreas_forecast_forecast_deviation` | *With a heating meter.* Measured minus forecast heating power in W for the last completed quarter-hour. Positive means more heating than expected. |

### Fireplace plan

*With External heat power.* **Fireplace plan** (`select.boreas_forecast_fireplace_plan`) is a setting for which fireplace firings to expect. See [The fireplace](#the-fireplace).

## Actions

Boreas has two actions. It has no triggers or conditions of its own: use its sensors in state, numeric state or template triggers and conditions.

### Get heating forecast

`boreas_forecast.get_forecast` returns the forecast for each 15 minutes, in local time, from the start of the current quarter-hour to the end of the weather forecast. It only returns data, so call it with a `response_variable`:

```yaml
action: boreas_forecast.get_forecast
response_variable: boreas
```

```json
{"forecast": [{"datetime": "2026-12-07T08:30:00+02:00", "watts": 1234.5, "p10": 980.0, "p90": 1710.0, "heat_watts": 3650.0, "external_watts": 0.0}]}
```

| Field | Meaning |
|---|---|
| `datetime` | Start of the quarter-hour. |
| `watts` | The expected heating electricity, like Heating power. |
| `p10`, `p90` | The likely range: heating should fall below `p10` only one time in ten, and rise above `p90` one time in ten. `null` for the first two weeks, and always with Household power only. |
| `heat_watts` | The expected heat demand, with heat output configured. |
| `external_watts` | The expected fireplace reading, with External heat power configured. |

The optional `config_entry_id` field picks the entry, but there is only ever one. [Metis Planner](https://github.com/Sopsy/ha-metis-planner) reads this action when you choose the Boreas Forecast entry as its **Heating forecast** input; you can also choose Boreas's **Heating power** sensor as Metis Planner's **Heating power** input when your heating only has an energy meter or shares its meter with hot water.

### Plan a firing

`boreas_forecast.plan_firing` tells Boreas when you will light the fireplace, so the forecast doesn't have to guess.

```yaml
action: boreas_forecast.plan_firing
data:
  start: "2026-12-20 18:30:00"
  size: 80
```

| Field | Meaning |
|---|---|
| `start` | Required. When you will light it: today or within the next seven days. |
| `size` | Optional, 0–200 %, 100 by default. How big the firing is compared with your usual one. 0 means no firing that day. |
| `config_entry_id` | Optional, as there is only one entry. |

A new plan for the same day replaces the earlier one, and a firing Boreas sees that day replaces both. Plans are saved at once and kept across restarts. The action needs External heat power, and shows an error without it.

## The fireplace

With **External heat power**, Boreas treats your fireplace or masonry heater as a heat store: each firing charges it, and it gives the heat back over hours or days. From the sensor alone, Boreas learns:

- **Firings:** when you light it, how fast it warms up and how high it usually peaks.
- **Cooling:** how fast it cools, including the slow tail of a heavy heater.
- **Your habit:** the usual time you light it, separately for workdays and weekends, and how likely a firing is on a given day. Cold days, a heater that is still warm and the day of the week all count, and recent weeks count most, so it follows the season.
- **The saving:** how much heating each kW of it saves, and how late that saving reaches the rooms.

The forecast includes the heat still in the heater and the firings still to come. Once Boreas sees a firing, it expects no other that day.

**Fireplace plan** sets which firings to expect:

| Option | Firings expected |
|---|---|
| Learned habit | Each day, by the learned chance, at your usual time. Once some of today's usual times have passed, only the chance of a later firing is left. |
| Every day | Every day at your usual time. If you're late, a firing is expected in the next 15 minutes until the day ends. |
| Only planned firings | Only those you plan with the action. The heater just releases the heat it already has, which suits a trip or the end of the season. |

Planned firings count in every plan. Planning makes a big difference: in a simulated house with a 3-tonne heater fired about twice a week, planning every firing cut the 48-hour forecast's daily error from 15% to 3%.

## Examples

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

Get a notification when tomorrow needs a lot of heating:

```yaml
triggers:
  - trigger: time
    at: "18:00:00"
conditions:
  - condition: numeric_state
    entity_id: sensor.boreas_forecast_heating_energy_tomorrow
    above: 40
actions:
  - action: persistent_notification.create
    data:
      title: Cold day ahead
      message: >
        Heating will use about
        {{ states('sensor.boreas_forecast_heating_energy_tomorrow') | float(0) | round(0) }} kWh tomorrow.
```

Stop expecting fireplace firings while you're away, and go back to your habit when you return:

```yaml
triggers:
  - trigger: state
    entity_id: input_boolean.away
    to:
      - "on"
      - "off"
actions:
  - action: select.select_option
    target:
      entity_id: select.boreas_forecast_fireplace_plan
    data:
      option: "{{ 'off' if trigger.to_state.state == 'on' else 'auto' }}"
```

The plan's options are `auto` (Learned habit), `daily` (Every day) and `off` (Only planned firings).

## How Boreas updates

- **Every five minutes**, on the clock, Boreas refreshes the forecast and all sensors.
- **The weather forecast** is fetched from your weather entity at most every 30 minutes.
- **Your inputs** are followed as they report. Each finished 15 minutes is learned; a meter that reports late gets up to three hours before its quarter-hour is learned without it.
- **The model** is updated with each new quarter-hour, and the bigger search for the balance point and delays runs once a day.
- **What Boreas learned** is saved at most once an hour. Fireplace plans and planned firings are saved at once.
- **Past history** is read once after Home Assistant starts, for each set of inputs. If the weather archive can't be reached, Boreas tries again after an hour, after six hours and then daily.
- **Energy sensors** are forecasts, not meters, so they keep no long-term statistics. Use your own meters for the Energy dashboard.

## Troubleshooting

**The forecast or most sensors stay `unknown`**

- Give it time; see [The first days](#the-first-days).
- Check that the weather entity gives an hourly forecast: run `weather.get_forecasts` with type `hourly` in **Developer tools → Actions**. Also look for `Hourly forecast from ... failed` under **Settings → System → Logs**.
- With heat output, Heating power and Expected COP also wait for a believable COP: eight hours with both meters and a temperature, with a COP between 0.8 and 8.
- Download diagnostics and look at `history_hours`. It counts the hours of history with each input, and `complete` counts those with all required inputs. Few `complete` hours point to an input without history.

**Boreas didn't learn from my history**

- Look for `No long-term statistics for ...` in the logs. Those sensors need a state class (`measurement` for power, temperature and wind; `total` or `total_increasing` for meters) and should appear under **Developer tools → Statistics**.
- Boreas only learns from hours that have your heating source, and Space heating heat output if you set it. If one of them has only a few days of history, so does Boreas, however long your other sensors' histories are. Check `electricity_hours` and `heat_output_hours` on Learning status.
- Boreas needs the weather archive for past temperatures where your Outdoor temperature sensor has no history, or if you have none. With an Outdoor temperature sensor, backfilling earlier hours waits until the sensor shares at least 24 hours with the archive, and Boreas retries automatically until it does. Look for `Could not read past weather from Open-Meteo`.
- Look for `Skipped ... statistics far above its usual use`. A meter that briefly read 0 makes Home Assistant count its whole total as one hour's use, and Boreas skips such hours. You can correct them under **Developer tools → Statistics**.
- The `statistics_read` and `past_weather_read` attributes of Learning status tell whether history and past weather were read.

**A repair issue appeared**

Boreas raises an issue under **Settings → System → Repairs** when:

- **an input can't be found:** choose a replacement with **Reconfigure**;
- **no history was found:** Boreas learns from live readings instead and tries again at the next restart. Check the state classes above;
- **past weather couldn't be read:** allow `archive-api.open-meteo.com` through your firewall, or ignore the issue. Boreas still learns, but sun gains take longer.

**The balance point stays `unknown`, or `validated` turns false**

It needs about eight days of hours with a temperature, plus either hours warmer than the balance point or a heat output meter. If it stops being validated or disappears, the last two weeks didn't fit what was learned. That is normal after changes to the house or the heating, and it relearns.

**No fireplace firings are expected**

Firings are forecast only after Boreas has seen one. Check `firings_seen` on Learning status, and that the sensor rises by at least 0.5 kW within an hour when you light the heater.

**The heat pump's COP looks too low**

If the heating electricity meter also covers hot water, add **Hot water heat output**. Otherwise hot water, which needs a higher temperature, pulls the COP down.

**Reporting a problem**

Choose **Download diagnostics** from the integration's menu and attach the file to a [GitHub issue](https://github.com/Sopsy/ha-boreas-forecast/issues). It contains statuses and how far learning has come, but not your entity IDs, readings or forecasts.

## Known limitations

- **Household power only** forecasts the part of your use that follows the weather. Heating that doesn't change with the weather can't be separated, so the forecast can be several percent low, and there is no forecast range.
- **One heating system per entry.** Add separate meters up into one sensor first.
- **Air conditioning** counts as heating.
- **Schedules:** night setbacks and heating schedules are learned as part of the daily pattern, not as a thermostat.
- **Sun:** gains are learned for east, south (north in the Southern Hemisphere) and west walls; a pole-facing window only counts through the general sunshine. They need sunny hours while the house is heated, so they settle over a season.
- **Past weather** from the archive describes an area of about 10 km and is a few days behind, so it is less exact than your own sensors.
- **Fireplace:** at most one firing a day is expected, at one usual time for workdays and one for weekends. Nothing is forecast until Boreas has seen a firing, not even planned ones, and a heater not fired for eight weeks starts its habit over.
- **Forecast range:** don't add `p90` up over a day: each quarter-hour's range holds for that quarter-hour, so the sum overstates the day.
- **Solar saving** is the sun's effect as Boreas learned it. With a heating electricity meter but no heat output meter it can read about a third low, and mild spring days read low too.
- **A design temperature colder than any weather seen:** the heat follows the learned heating line, but the heat pump's COP is assumed to keep falling, so the design electricity may be overstated.
- **History** covers a rolling two years, with older weeks counting less, so Boreas follows changes to the house. Only the coldest hour seen is kept longer.

## Removing Boreas Forecast

1. Remove Boreas's sensors from your automations, and clear Metis Planner's **Heating forecast** and **Heating power** inputs if they use Boreas.
2. Delete the Boreas Forecast entry under **Settings → Devices & services**. This removes its entities and everything it learned. Your input sensors and their statistics stay.
3. Uninstall Boreas Forecast in Marketplace and restart Home Assistant.

## License

MIT. Helios Forecast inspired the idea of learning from long-term statistics and the forecast action; no code is shared with it.

<!-- ha-marketplace:exclude-start -->
## Development

This part is for contributors, and for anyone who wants the exact rules behind the numbers.

### Quality scale

Boreas Forecast follows the Platinum rules of the [integration quality scale](https://developers.home-assistant.io/docs/core/integration-quality-scale/rules). In practice:

- **Setup:** a config flow with a reconfigure step and a single entry (`single_config_entry`). Both actions are registered in `async_setup` and raise translated `ServiceValidationError`s.
- **Entities:** a service device groups them; each has a unique ID, `has_entity_name` and a translation key. Diagnostic and configuration entities have entity categories, and every platform sets `PARALLEL_UPDATES`.
- **Translations:** entity names, states, attributes, exceptions and repair issues are in `translations/en.json`, and icons in `icons.json`.
- **Runtime:** the coordinator lives in `ConfigEntry.runtime_data`, and the entry unloads and reloads without a restart.
- **Repairs and diagnostics:** repair issues cover missing inputs, missing history and an unreachable weather archive. Diagnostics export no configuration or measured values.
- **Web session:** the Open-Meteo archive is read with Home Assistant's shared web session.
- **Typing and tests:** strict mypy on the integration, tests and scripts; 100% config-flow coverage and more than 95% in every module, counting lines and branches.
- **Not applicable:** rules about discovery, reauthentication and devices that come and go, as Boreas is a calculated service without devices or accounts.

### Code layout

- [`__init__.py`](custom_components/boreas_forecast/__init__.py): setup, unload and the two actions.
- [`config_flow.py`](custom_components/boreas_forecast/config_flow.py): setup and reconfigure, with input validation.
- [`coordinator.py`](custom_components/boreas_forecast/coordinator.py): reads the inputs, imports history, and fits and forecasts off the event loop.
- [`model.py`](custom_components/boreas_forecast/model.py): routine, weather response, balance point and delay search, and forecast.
- [`history.py`](custom_components/boreas_forecast/history.py): quarter-hour and hourly history storage, pruning, coverage, coldest hour, and measured COP.
- [`regression.py`](custom_components/boreas_forecast/regression.py): sign-constrained within-group ridge regression, KKT active-set solver, and thermal lag search.
- [`solar.py`](custom_components/boreas_forecast/solar.py): solar geometry, refraction-corrected elevations, facade irradiance, and smooth-FFT thermal release convolution.
- [`cop.py`](custom_components/boreas_forecast/cop.py): heat pump COP curve learning by outdoor temperature band.
- [`quarters.py`](custom_components/boreas_forecast/quarters.py): turns live power and cumulative meters into complete UTC quarter-hours.
- [`meter.py`](custom_components/boreas_forecast/meter.py): normalizes sensor reports into units and live rates.
- [`weather.py`](custom_components/boreas_forecast/weather.py): the weather entity, its hourly forecast and the local sensors. Local temperature takes precedence for observations and the current quarter, then the hourly forecast, moved by the learned sensor offset. Sunshine is clear sky × sun elevation, calibrated by irradiance or solar power.
- [`statistics.py`](custom_components/boreas_forecast/statistics.py): reads hourly long-term statistics through the Recorder executor.
- [`recent.py`](custom_components/boreas_forecast/recent.py): turns the Recorder's recent state changes into quarter-hours.
- [`archive.py`](custom_components/boreas_forecast/archive.py): reads past hourly weather from the Open-Meteo archive.
- [`heat_source.py`](custom_components/boreas_forecast/heat_source.py): learns a heater's firings, cooling, rise and habit from its reading, and forecasts it over the firings that may come.
- [`spread.py`](custom_components/boreas_forecast/spread.py): scores earlier forecasts against measured heating, for the published range and the forecast error, bias, skill and deviation sensors.
- [`sensor.py`](custom_components/boreas_forecast/sensor.py), [`select.py`](custom_components/boreas_forecast/select.py) and [`entity.py`](custom_components/boreas_forecast/entity.py): the entities and their shared device info.
- [`storage.py`](custom_components/boreas_forecast/storage.py), [`diagnostics.py`](custom_components/boreas_forecast/diagnostics.py), [`helpers.py`](custom_components/boreas_forecast/helpers.py) and [`const.py`](custom_components/boreas_forecast/const.py): saving, diagnostics, weighting and local-calendar helpers, and constants.
- [`scripts/simulate_house.py`](scripts/simulate_house.py) simulates a heat-pump house and a household with a fireplace, and reports the forecast's errors. [`scripts/render_brand.py`](scripts/render_brand.py) draws the brand images and writes [docs/boreas-forecast-logo.svg](docs/boreas-forecast-logo.svg).

### Inputs in detail

- **Weather forecast:** setup only offers and accepts weather entities with an hourly forecast. Steps of up to six hours, as some providers give later in their forecast, are interpolated. Providers such as Met.no leave out the hour under way, so after a restart the live readings lead to the first hour listed. Without a Wind speed sensor, the entity's wind speed, when it reports one, lets Boreas learn how wind raises heating.
- **Outdoor temperature:** a sensor in `°C`, `°F` or `K`. It measures the current quarter better than the weather entity, and its long-term statistics are more accurate than the weather archive for the past.
- **Wind speed:** a sensor in any wind unit, such as an anemometer on the roof or a mast. Boreas learns the wind's effect from its quarter-hour means and long-term statistics instead of the weather entity's and the archive's wind. The forecast describes open terrain at 10 m, so a sheltered sensor reads lower and a high one may read higher. Boreas learns how the sensor compares with the forecast wind, weighting the last week most, and forecasts with the forecast wind scaled to the sensor, by 0.1 to 3 times.
- **Heating electricity meter:** cumulative energy used by the heating, including resistive backup, in any energy unit.
- **Household power:** total household demand in `W` or `kW`, including electric heating. Used only without a heating electricity meter.
- **Space heating heat output:** cumulative heat delivered to the heating system. Needs the heating electricity meter.
- **Hot water heat output:** cumulative heat delivered to hot water. Needs the space heating heat output.
- **External heat power:** heat output of a non-electric heater in `W` or `kW`. Boreas learns how much each kW of it saves heating, and how late.
- **Solar irradiance:** instantaneous local `W/m²`. Improves the sunshine estimate, and its long-term statistics fill in past sunshine.
- **Live solar power:** instantaneous solar production in `W` or `kW`. Calibrates the sunshine estimate when there is no irradiance sensor, and its long-term statistics fill in past sunshine.
- **Design temperature:** in `°C`, −60 to 20. Empty means the coldest hour seen: the coldest hourly mean outdoor temperature in the history, kept even after the history's two years. Setting or changing it starts that record from the value; clearing it later starts the record from the current outdoor temperature. Colder hours after that lower it.
- **Forecast attribute:** adds a `forecast` attribute with `datetime` and `watts` to the power sensors. It is kept out of Recorder.
- Each meter can only be used once.

### Meters and live readings

- Cumulative meters can report up to three hours apart. The energy between two changes of a meter's total is spread evenly over the quarter-hours in between, so hourly meters work.
- Meters that report only when their total changes, such as heat pumps counting whole `kWh`, work too: while the sensor stays available, a total unchanged for two hours counts as no use.
- Live rates come from the last 15 minutes or, for such coarse meters, from at least their last two steps within two hours. They fall when a meter stays silent longer than its steps have been apart.
- Live power must be read at least every 20 minutes to count as continuous.
- A meter total that falls by 10% or less is held at the previous total. As in Home Assistant, only a larger fall counts as a reset, and a drop followed by a return to near the earlier total is ignored as a glitch.
- With a hot water meter, Heating power is the live heating electricity whenever no hot water is being made, even while the heat output meter has not stepped yet.

### What Boreas learns from

Boreas uses the most direct measurement configured:

- **Heat output and heating electricity:** Boreas learns heat demand from the heat output, and the COP from heat output divided by electricity in 2 K bands of outdoor temperature. The electricity forecast is heat demand divided by the COP at the forecast temperature. This captures a heat pump's falling COP on cold days, which a meter for electricity alone cannot separate from heat loss.
- **Hot water:** with a hot water meter, Boreas learns separate COPs for space heating and hot water, which needs a higher supply temperature, and only space heating's share of the electricity is reported as heating. Once the hot water meter has any history, the COPs are learned only from the hours it covers, so a hot water meter added later doesn't charge earlier hot water to space heating.
- **Heating electricity meter:** Boreas learns heating electricity per quarter-hour slot and day type, and how it changes with the weather.
- **Household power:** heating is the part of household demand that follows the weather. Boreas separates it from everything else with its own usage pattern, so the forecast is only the weather-driven part.

### Learning from existing history

- **Long-term statistics:** after Home Assistant starts, Boreas reads up to two years of hourly statistics for Outdoor temperature, Wind speed, the heating source, the heat output meters, External heat power, Solar irradiance and Live solar power, once for each configuration of these inputs. It only fills in values the learned history lacks, so after a change of one input, its values are filled back in from statistics.
- **Statistics need** Recorder and inputs with a state class: `measurement` for power, temperature and wind, `total` or `total_increasing` for meters. Inputs without statistics are named in the log as `No long-term statistics for ...`, on the first attempt only. Hours with a negative meter change, such as a replaced meter, are skipped.
  - So are hours (and recent quarters) of a meter with over ten times its usual high, the 95th percentile of its active periods, or over 20 kW (50 kW for thermal heat output and hot water meters) while it has less than a day of use. When a meter briefly reads 0, Home Assistant takes its return for a reset and counts its whole total as that hour's use. Such periods are logged as `Skipped ... far above its usual use`. Live readings ignore such a glitch.
- **Recent states:** Recorder also keeps every state change for its purge window, 10 days by default, with or without a state class. Boreas reads those first, in quarter-hours, as it would have learned them live, and the hourly statistics fill in the rest. So meters without a state class, or only a few days old, count from the start, and the recent days keep their quarter-hour detail.
  - Each sensor is read a day at a time, at most 56 days back, in the units it reports now. Readings a live sensor would reject, such as a negative meter total, are skipped.
  - Recorder keeps no changes while Home Assistant is down. Where every input stayed silent for over two hours, Boreas assumes it was down: a meter's unchanged total there counts as unknown rather than as no use, and other readings aren't held through it. With a single input, its own silence counts the same.
  - If neither source has a usable hour, a repair issue says so and Boreas tries again at the next start.
- **Weather archive:** weather entities keep no history, so Boreas fills in past sunshine, wind and outdoor temperature from the Open-Meteo archive. It asks once for each configuration, for the same two years at Home Assistant's location rounded to about 10 km.
  - Sunshine comes from Solar irradiance first, then Live solar power, then the archive's measured irradiance.
  - Temperature comes from Outdoor temperature's history. The archive's temperature fills the hours it lacks, such as before its statistics begin, moved by how much warmer the sensor read than the archive on average, once they share a day of hours. Without the sensor, the archive's temperature is used as it is.
  - Wind comes from Wind speed's statistics; the archive's wind fills earlier hours, scaled to the sensor once they share a week of hours.
  - Sun learning needs many sunny hours while the house is heated, so this lets it start from two winters instead of the weeks since install.
  - If the archive can't be reached, Boreas still learns from statistics, without past sunshine and wind, raises a repair issue and tries again, together with the statistics, after an hour, after six hours and then daily. Without an Outdoor temperature sensor, the statistics also need the archive for the temperature; with one, a missing archive never stops the statistics from being learned.

### How the forecast works

- **Weather response:** heating is linear in the degrees below the balance point. It has an immediate part, from the current temperature, and a delayed part, from the temperature smoothed over the thermal time constant.
  - Without heat output, electricity also rises faster from 10 K below the balance point, as a heat pump's COP falls in the cold; with heat output, the learned COP does this.
  - Cooling starts at 22 °C; hotter or sunnier weather above it never reduces demand.
  - Wind raises heating in proportion to the degrees below the balance point. Where the wind is unknown, in older statistics or the forecast, the usual wind of heating weather stands in.
  - The response is learned from hourly means, within each local hour, day type and 8-week block, so seasons, lighting and holidays don't look like heating.
  - Hours when heating stood idle while external heat was on, and the two hours after, are left out, as the rooms may then have been warmer than needed.
  - Coefficients are shrunk until there is enough data, and colder or windier weather can never reduce heating.
- **Sun:** sunshine saves a fixed amount of heat once the house needs heating, both on the ground and through windows.
  - From the sun's direction and elevation at Home Assistant's location, for every quarter-hour, Boreas works out how much sun falls on walls facing east, south (north in the Southern Hemisphere) and west. It learns each wall's gain at sun elevations of 0, 5, 10, 15, 20, 30 and 45°, linear between them. So west windows save heat in the afternoon and not in the morning, and trees or buildings that shade the low sun, or eaves that shade the high sun, are learned as they are. A window facing between two walls gets some of both.
  - Window gains never add heating; sunshine on the ground may. Where the history has few sunny hours at an elevation, a wall's gain follows its neighbouring elevations.
  - When the weather forecast has no cloud data, the recent average sunshine for that time of day is used.
  - The sun or solar power calibration starts once it has about an hour of good sun.
- **Stored sun heat:** sun through windows warms the rooms at once, but sun on the roof and walls first heats their mass: a dark concrete wall can reach 60 °C in the sun and still be 40 °C at night.
  - Boreas learns a gain for the roof and for each wall that reaches the rooms through two smoothing stages, so little arrives at once and most of it hours later, then fades.
  - The sun delay, the average hours this takes, is learned for the house, from a few hours for a light facade to two days for a heavy one.
  - The forecast carries on the heat of the last days' sun, so a sunny afternoon also lowers the evening and night forecast. Stored heat never adds heating.
- **Forecast temperatures:** hourly forecast values are interpolated to each quarter-hour. Boreas learns from the local sensor but forecasts with the weather forecast, and the two often differ by a degree or two, more at some times of day. It tracks how much warmer the sensor reads than the forecast for each hour of the day, weighting the last week most, and moves forecast temperatures by that once it has about a day of data.
- **Balance point and delay:** once a day, Boreas tries balance points from 8 to 20 °C and delays from 0 to 168 hours, and picks the pair that best explains the history, with stored sun heat at a 12-hour delay so the sun isn't taken for a slower house.
  - All delays are compared on the same hours, those after the longest delay's warm-up. At least a week of hours must remain, and the warm-up must reach a day, so the search starts after about eight days and a short history compares only the shorter delays.
  - Once the last two weeks hold two days of hours and twelve days of history come before them, after the warm-up, the pair is picked without those last two weeks. With a week's warm-up for the longest delays, that takes about five weeks of history.
  - It then narrows the delay down to the hour, so light and heavy houses each get their own; a delay must explain the history clearly better than none.
  - Once the history has 100 hours of sunshine, the sun delay is picked from 0 to 48 hours and narrowed down the same way, and must also explain the history clearly better than none; the delay is then narrowed again with it.
  - A balance point needs a day of hours on both sides of it. Otherwise, such as with a winter-only history, heat output still shows it: the daily pattern only moves heat between hours, so the heat the weather explains must reach zero at the balance point, and Boreas picks the one where it does. Without heat output, 18 °C is used and the sensor stays `unknown`, as heating electricity also covers hot water and standby.
  - When the history can't tell pairs apart, the one nearest 18 °C wins. The previous choices stay unless others explain the history clearly better.
  - They are validated if they forecast the last two weeks at least as well as heating from 18 °C without delay, and replaced by that simple model if they forecast them more than 5% worse.
  - Gaps of up to a day in the temperature history are bridged along a straight line.
- **Beyond the temperatures seen:** the heating line continues into colder weather, so a record cold snap still raises the forecast. Without heat output, the rise from the falling COP continues along its last slope. Cooling and sunshine terms follow the temperature up to 5 °C beyond the temperatures seen. The COP continues to fall below the coldest band seen, along the slope through all bands, but never below 1, so the forecast is never below direct electric heating.
- **COP:** it is relearned every quarter-hour from all hours with heat output, in 2 K bands of outdoor temperature, each at the mean temperature of its hours. A band counts from its first hour: it starts from the line through all bands and follows its own hours as they add up, so a new cold record corrects the curve at once. Recent hours count most, halving every week, so the curve follows changes such as a new heating curve. Heating power and Expected COP need eight hours with both meters and a temperature, at a COP between 0.8 and 8.
- **Fireplace:** the reading above its cold level is a term of the weather response: heat at once and, through one smoothing stage, heat that arrives a mean of the fire delay later.
  - So heat loss per degree, the balance point and thermal lag are the house's own, with the heater's heat counted, and the design heat load is the house's need without the heater.
  - Each kW of the reading saves a learned amount, never below zero, so a reading whose scale is off is corrected, and a heat pump that barely cuts back while the fire burns learns a small saving.
  - The fire delay is picked from 0 to 48 hours once the history has 48 hours with the heater warm, narrowed down to the hour, and must explain the history clearly better than none, the same way as the sun delay; the thermal delay is then narrowed again with it.
  - The forecast carries on the release of the last days' readings.
- **History:** quarter-hour readings are kept for eight weeks, then averaged into hourly means kept for two years. The weather response weighs each hour less, by half every 180 days. Changing the heating meter or household power starts a new history; changing other inputs only clears what was measured with them, and their calibrations (sun, wind and temperature offset) are kept unless their own inputs change.
- **Coldest hour seen:** kept apart, so it outlasts the two years. It is an hourly mean, and an hour whose quarter-hour readings differ by more than 5 K, or colder than −70 °C, never counts, so a single faulty reading can't set it.
- **Design heat load:** the forecast's own model through a steady day at the design temperature, without sun, in the usual wind, with workdays and weekends weighted as they come. Colder than the history saw, heating continues along its line, as in the forecast.

### The fireplace model

From External heat power's own readings, Boreas learns:

- **Firings:** a rise of at least 0.5 kW within an hour that lasts, so 100 W steps and short blips don't count. A refuel within three hours is the same firing. A firing whose reading has turned down by more than 0.1 kW from its highest is treated as past its peak.
- **Cooling:** how fast the reading falls at each level when no firing is under way, as an hourly rate, so the slow tail of a heavy heater is learned as it is. The reading it settles at when cold counts as zero. Until enough cooling readings are seen, a warm heater releases about 9.5% of its heat an hour.
- **The rise:** how long a firing takes to peak and the usual peak. A firing under way follows it, scaled by how far it runs ahead of or behind the usual one.
- **The habit:** the usual firing time, separately for workdays and weekends once each has three firings. The chance of a firing on a day comes from the days like it in outdoor temperature, in the heat still in the heater, and in day type. Recent weeks count most, so it follows the season. Firings are learned from the last eight weeks of quarter-hours.
- **What it saves:** how much each kW of the reading saves heating at once and through a delay of up to 48 hours, as the heater's surface heats the rooms later than its core reading rises (see the fireplace term above).

The forecast holds the heat still in the heater and the firings to come. As a firing's chance depends on the heat left from the ones before, Boreas weighs every combination of firing and not firing across up to the first five uncertain days (at most 32 scenarios; further uncertain days continue with their expected firing size), and the heating forecast is their weighted mean. Once a firing is seen, no other is expected that day.

- **Learned habit:** on each day by the learned chance, at the usual time. Once some of today's usual firing times have passed, only the share of firings that usually come later, at their middle time.
- **Every day:** every day at the usual time; a late one is expected in the next quarter-hour until the day ends.
- **Only planned firings:** none, so only the heat already in the heater is released.
- **Planned firings** apply in any plan, for their own day. A size is a percentage of the usual firing.

### Forecast range and the forecast action

- **Rows:** one per quarter-hour in local time, from the start of the current quarter to the end of the weather forecast.
- **Range:** Boreas remembers what it forecast for a quarter-hour at seven lead times, from the current quarter to two days ahead, and compares each with the heating measured later. The 10th and 90th percentile of the last two weeks of these errors at each lead give `p10` and `p90`; quarters between two lead times use the longer one.
  - The errors are scaled by the forecast plus its mean, so the range widens on cold days with more heating and narrows in mild weather.
  - With heat output, it scores space heating's share of the electricity, as published.
  - The range covers the weather forecast's own errors, which grow with the lead time, as well as the model's.
  - It needs two weeks of measured heating, and starts again when the heating meter or the heat output meters change. With Household power only, `p10` and `p90` are always `null`.
  - Where a fireplace firing may or may not come, they also span both: the 10th and 90th percentile of the heating over the firings that may come.
- **Expected values:** `watts` and `heat_watts` are expected values over the firings that may come, weighted by their chance.
- **`config_entry_id`** is optional, as there is only one entry. It matches Helios Forecast's action, so a planner can read both the same way.
- **Metis Planner:** its **Heating forecast** input selects the Boreas Forecast entry and reads the action through it, while **Heating power** takes a heating power meter — or Boreas's **Heating power** sensor, which Metis ignores whenever `measured` is `false`. It learns household demand without space heating, then adds this forecast back. Any other planner can do the same.

### When sensors become available

- Heat demand, Heating power, Solar saving and Expected COP need about eight hours with the required inputs before the model estimates them. With heat output, Heating power and Expected COP also need a plausible COP.
- The balance point, thermal lag, time constant, sun heat delay and effective outdoor temperature need about eight days: a week of hours after a day for the smoothed temperature to settle.
- Heat loss per degree and Design heat load need two weeks, and weather that varied enough to pin the heat loss down: the state stays `unknown` until its `standard_error` is within a tenth of it. The attributes show the estimate before then.
- Forecast deviation appears after the first completed quarter-hour that had a forecast when it began, and clears if no quarter settles within three hours.
- Forecast error, Forecast bias and Forecast skill need a day of complete hours forecast a day earlier (with at least 0.5 kWh measured); Forecast skill also needs measured heating from the same hour a day earlier. All four keep long-term statistics so they can be plotted over time with a Statistics graph card.
- Learning status is `collecting` until the weather response is learned, `learning` until the heat loss per degree, balance point and delay are, then `learned`, and `validated` once they forecast the last two weeks at least as well as heating from 18 °C. That check needs about five weeks of history (see the balance point and delay search above).

### Sensor reference

| Sensor | Details |
|---|---|
| Heating power | Heating electricity right now in `W`: measured with a heating meter, or estimated by the model until the meters give a rate (`measured` is `true` or `false`). With Household power only, it is always an estimate (`measured` is `false`): its changes are reliable, but its level can be several percent low. Air conditioning counts as heating. |
| Heat demand | With heat output: heat delivered to space heating right now, as measured, or estimated by the model until the heat output meter gives a rate (`measured` is `true` or `false`). |
| External heat forecast | With External heat power: its current reading. `stored_heat` is the `kWh` above the cold reading it will still release, on the sensor's scale; `next_firing` and `firing_chance`, the chance of a firing on each day of the forecast in percent; `firings_per_week`, `usual_firing_time` and `firing_time_spread` in hours; `usual_peak`, `time_to_peak` and `half_cooling_time`, the hours from the peak until half of it is left; `cold_reading`; and `plan`, the Fireplace plan. Once learned, `saving_per_kw` is the heating saved per kW of the reading, `fire_delayed_share` the part of it that arrives later, and `room_heat_delay` the hours it lags. |
| Heating energy today | With a heating meter: heating electricity in `kWh` from local midnight, as measured, plus the forecast for the rest of the day. `measured` is the part so far; quarters a late meter has not reported yet count as forecast. |
| Heating energy tomorrow | The forecast for tomorrow in `kWh`, and `heat_demand` in `kWh` with heat output. `unknown` while the weather forecast doesn't reach the end of tomorrow. |
| Peak heating power next 24 h | The highest quarter-hour of heating electricity forecast for the next 24 hours, and `at`, when it starts. |
| Solar saving | Heating electricity the sun saves right now, in `W`, as the model learned it: through windows at once, and `stored`, the part the roof and walls release from earlier sun. 0 while the house needs no heating. |
| Solar saving today | What the sun saves from local midnight to the end of today in `kWh`: learned quarters so far and the forecast for the rest, with `tomorrow` in `kWh`. |
| Effective outdoor temperature | The outdoor temperature as heating feels it: the delayed share of heating follows the temperature smoothed over the thermal time constant. Nearly flat for a heavy house, close to outdoor for a light one. `outdoor` and `delayed` are the two parts. `unknown` until the delay is learned. |
| Measured COP | With heat output: heat output, including hot water when it is metered, per heating electricity over the last 24 hours, with `last_7_days`, `last_30_days` and `last_365_days`. |
| Heating balance point | Once the history has a day of hours both warmer and colder than it, it is learned from where heating starts. With heat output and a winter-only history, it is `estimated` from where heat output would fade to nothing; otherwise it stays `unknown` and the forecast uses 18 °C. `validated` tells whether it forecast the last two weeks at least as well as heating from 18 °C; `data_days` counts days of usable data. |
| Heat loss per degree | With heat output. Heat demand in `W/K` below the balance point in the usual wind of heating weather, `mean_wind_speed`. `immediate_w_per_k` and `delayed_w_per_k` split it, both in calm weather, and `wind_w_per_k` is what the usual wind adds. `solar_gain` lists, for the east, south and west walls (north in the Southern Hemisphere), the watts the sun saves in full sun on that wall at sun elevations from 0° to 45°: low values at low elevations mean shading by trees or buildings, and at high elevations by eaves. `stored_solar_gain` lists, for the roof and the east, south and west walls (north in the Southern Hemisphere), the watts that full sun on it saves later. |
| Heating electricity per degree | Without heat output. The same for heating electricity, averaged over the heating season, plus `cold_w_per_k`: what a heat pump's falling COP adds on average. |
| Thermal lag | The thermal time constant times `delayed_share`, the delayed part's share of heating in percent. |
| Thermal time constant | The time constant in hours of the delayed part of heating. |
| Sun heat delay | The average hours sun heat on the roof and walls takes to reach the rooms. |
| Design heat load | With heat output: the mean heat demand in `W` through a day at the design temperature, in the usual wind and without sun, once the delayed part has caught up. `unknown` until Heat loss per degree is learned. `peak` is that day's highest quarter-hour, and `electricity` and `cop` the heating electricity at the COP the learned curve expects there. |
| Design heating power | Without heat output: the same as heating electricity, with `peak`. |
| Design temperature | The coldest hour seen, as an hourly mean, or the Design temperature setting while nothing colder has been seen since. `seen_at` is that hour, or when the setting started it. |
| Expected COP | With heat output. The COP the learned curve expects at the current outdoor temperature, with `at_minus_15_c`, `at_minus_7_c`, `at_2_c` and `at_7_c`, and `hot_water` with a hot water meter. It is the system COP: resistive backup and defrost count whenever the heat output meter includes them. |
| Learning status | `complete_hours` counts the hours of history with the required inputs; `electricity_hours`, `heat_output_hours` and `temperature_hours` those with each one; `external_heat_hours` those left out because heating stood idle while external heat was on; `firings_seen` the firings of the last eight weeks; `data_days`; and `statistics_read` and `past_weather_read` whether long-term statistics and the weather archive were read. |
| Forecast error | With a heating meter: the error of hourly energy in percent of the energy measured, for forecasts made 24 hours earlier, over up to two weeks. `daily_error` is the same for whole local days, `scored_days` and `hours` count the days and complete hours scored, `measured_kwh`, `forecast_kwh` and `mean_absolute_error_w` show what was scored, and `hourly_error_by_lead` lists the hourly error of forecasts made from now to 48 hours ahead. |
| Forecast bias | With a heating meter: measured minus day-ahead forecast energy over up to two weeks, in percent of measured energy. Positive means heating used more than forecast; near 0 is best. `hours` counts the complete hours scored and `daily_bias_kwh` gives the bias per day. |
| Forecast skill | With a heating meter: how much smaller the day-ahead hourly error is than repeating the same local hour a day earlier, in percent over up to two weeks. Above 0 beats 24-hour persistence; compare skill rather than error across seasons, as percentage error grows in mild weather. `hours` counts the paired hours and `baseline_mean_absolute_error_w` gives yesterday's hourly MAE. |
| Forecast deviation | With a heating meter: measured minus lead-0 forecast heating power in `W` for the last completed quarter-hour, clearing after three hours without a settled quarter. `measured_heating_w`, `forecast_heating_w`, `window_start` and `window_end` describe that quarter. |

The large attributes (`forecast`, `firing_chance`, `solar_gain`, `stored_solar_gain` and `hourly_error_by_lead`) are kept out of Recorder. Diagnostics also report `history_hours`, `firings_seen`, `fire_delay` and `fireplace_plan`.

### Limitations in detail

- **Thermal model:** heating is linear below the balance point, with one thermal time constant. Without heat output, heat loss and the falling COP can't be fully told apart, so `immediate_w_per_k` and `cold_w_per_k` trade off; their sum is reliable.
- **Stored sun heat:** the roof and all walls share one sun delay. As they see the same sun, their gains can trade off; their sum is reliable. Sun through windows that a heavy floor stores is learned partly as instant and partly as stored. While cooling, the sun still counts in the same hour only.
- **Wind speed sensor:** until it has seen a few hours of wind along with the forecast, the forecast wind is used as it is. The scale is one factor for all wind directions.
- **Solar saving:** in a simulated house it came within 5–12% of the true daily saving with heat output, but about a third low with a heating electricity meter only, as sun savings are then learned at the average COP. On mild days near the balance point the saving phases out with the current temperature, so spring savings read low.
- **Design heat load colder than the history:** the heat follows the heating line, but the electricity uses the COP curve extended towards 1, so it overstates the electricity of a heat pump that keeps a better COP there.
- **Fireplace:** the habit needs two or three weeks of firings to settle. A firing's chance is weighed, but its time spread is not. The saving per kW and its delay need a heat output meter or heating electricity meter, and about 5–10 firings to settle; with Household power only, a heater that overheats the rooms is not told apart. In a simulated house with a 3-tonne heater, the 48-hour forecast's hourly error with a heat output meter was 458 W, against 1000 W before and 655 W with the sensor left out, and heat loss per degree came within 3%. Its daily error stays about 15% from the uncertain firings alone, unless they are planned.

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

CI uses strict `mypy`, also on the tests and scripts, and requires 100% config-flow coverage and more than 95% in each integration module, counting lines and branches. It also runs weekly to catch new hassfest and HACS rules, and Dependabot updates the pinned actions.

`python scripts/simulate_house.py [--root CHECKOUT] [--json OUT] [--seed SEED]` runs the simulated houses and prints the forecast's errors, a quick check after model changes.

After CI passes, publish a GitHub release matching the [manifest version](custom_components/boreas_forecast/manifest.json).
<!-- ha-marketplace:exclude-end -->
