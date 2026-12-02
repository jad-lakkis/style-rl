# Assetto Corsa Ferrari SF70H in OCD (car preset `ac_sf70h`)

- `replica.json`: the car as OCD parameters (mass, inertia, aero, tyres, brakes, powertrain, steering), generated from the game's data files by `style_rl/accar/` and `scripts/ac_car_to_ocd.py`.
- `ocd_envelope.json`: measured grip and braking envelope of this car in OCD (new aero), used by the driver agent for limits and the quasi-steady-state lap.
- `ocd_envelope_old_aero.json`: the same with the earlier aero stand-in.

The full table (game value, OCD parameter, how sure) and the file map are in the OCD repository, branch `ac-sf70h-car`, folder `ac_sf70h_car/`.
