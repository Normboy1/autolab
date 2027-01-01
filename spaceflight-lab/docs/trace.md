# Requirements to tests

Made by `python tools/verify.py --write` from [requirements.toml](requirements.toml). Do not edit.

| Requirement | Tests that prove it |
|---|---|
| TIM-001 | Time.LeapSeconds<br>Time.ReadsWritesAndRefuses<br>Time.TerrestrialTimeAndUt1 |
| FRM-001 | Frames.AgreeWithTheStandardLibrary |
| FRM-002 | Frames.EarthRotationTable<br>Frames.PositionOfThePole |
| FRM-003 | Frames.GeodeticThereAndBack |
| SKY-001 | Frames.AgreeWithTheStandardLibrary |
| SKY-002 | Sky.ShadowOfTheEarth |
| ATM-001 | Sky.AirDensity |
| ORB-001 | Sgp4.MatchesThePublishedResults |
| ORB-002 | Sgp4.ReportsDecayAndBadElements |
| ORB-003 | Ephemeris.InterpolationError<br>Ephemeris.ReadsAndInterpolatesNasasFile<br>Ephemeris.RefusesWhatItDoesNotUnderstand<br>ground: test_a_trajectory_with_a_manoeuvre_is_left_out |
| ORB-004 | Propagator.TwoBodyOrbitClosesOnItself |
| ORB-005 | Propagator.GravityIsTheSlopeOfItsPotential |
| ORB-006 | Propagator.DragTakesHeightAway |
| ORB-007 | Propagator.PredictsTheSpaceStation |
| ORB-008 | Sgp4.AgreesWithNasaOnTheSpaceStation |
| PAS-001 | Passes.AgreeWithSkyfield<br>Passes.CutAtTheEnds<br>Passes.LookAngles |
| SIM-001 | Spacecraft.SameSeedSameBytes |
| SUB-001 | PowerThermal.BatteryLimits<br>PowerThermal.NoEnergyAppearsOrDisappears |
| SUB-002 | PowerThermal.ArrayTemperatureMatchesTheFormula<br>PowerThermal.NoEnergyAppearsOrDisappears |
| SUB-003 | Spacecraft.HealthyFor48HoursWithoutAFalseAlarm |
| HLT-001 | Faults/Diagnosis.NamesTheRightFaultAndNoOther/0<br>Faults/Diagnosis.NamesTheRightFaultAndNoOther/1<br>Faults/Diagnosis.NamesTheRightFaultAndNoOther/2<br>Faults/Diagnosis.NamesTheRightFaultAndNoOther/3<br>Faults/Diagnosis.NamesTheRightFaultAndNoOther/4<br>ground: test_a_fault_is_reported_and_restart_clears_it |
| HLT-002 | Spacecraft.HealthyFor48HoursWithoutAFalseAlarm |
| HLT-003 | Spacecraft.SavesItsBatteryWhenHalfTheArrayIsLost |
| TLM-001 | Packet.KnownBytes<br>ground: test_a_marker_cut_in_two_after_rubbish<br>ground: test_any_cut_of_the_stream_gives_the_same_packets<br>ground: test_reads_what_the_cpp_program_writes |
| TLM-002 | Packet.KnownBytes<br>ground: test_damage_never_becomes_a_value |
| TLM-003 | Spacecraft.NoiseOnTheLinkDamagesPacketsButNotTheSatellite<br>ground: test_a_damaged_length_does_not_block_the_stream<br>ground: test_a_marker_cut_in_two_after_rubbish<br>ground: test_a_noisy_link_is_counted<br>ground: test_damage_never_becomes_a_value<br>ground: test_lost_packets_are_counted_across_the_wrap |
| TLM-004 | ground: test_generated_header_is_current<br>ground: test_reads_what_the_cpp_program_writes |
| GND-001 | ground: test_edges_of_the_limits<br>ground: test_limits_need_three_in_a_row |
| GND-002 | ground: test_silence_is_noticed_once_and_its_end |
| GND-003 | ground: test_a_fault_is_reported_and_restart_clears_it<br>ground: test_a_noisy_link_is_counted<br>ground: test_a_trajectory_with_a_manoeuvre_is_left_out<br>ground: test_tracks_agree_with_telemetry_and_with_nasa |
| GND-004 | ground: test_nonsense_from_a_display_is_refused<br>ground: test_other_web_pages_cannot_connect<br>ground: test_the_web_server_stays_in_its_folder |
| DAT-001 | ground: test_a_bad_answer_never_replaces_good_data<br>ground: test_downloads_once_in_two_hours |
| DAT-002 | ground: test_a_bad_answer_never_replaces_good_data<br>ground: test_no_network |
| DAT-003 | ground: test_every_source_says_what_it_is |
| VIS-001 | web: positions are right to a metre<br>web: puts the night on the side away from the Sun<br>web: the Earth turns on through a full turn<br>web: the drawn Earth is turned as the physics says<br>web: the place below is right to 50 m, across the date line too |
| VIS-002 | ground: test_tracks_agree_with_telemetry_and_with_nasa |
| VIS-003 | web: does not store a point or an event twice<br>web: forgets the old mission after a restart<br>web: runs a clock that follows, never goes back, and stops with the telemetry |
