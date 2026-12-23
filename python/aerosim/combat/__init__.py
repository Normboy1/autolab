"""Drone dogfight game on the aerosim flight-dynamics model.

Two teams of AI-flown Storks fight with a fictional forward gun. Every aircraft flies on the same
QuadplaneFDM physics used for the ArduPilot sim-to-real work (real props, motors, battery, servos, stall,
wind). Hits damage individual parts (wings, tail, motor, battery, avionics), and the damage changes how
the aircraft flies.

This is a game: it is separate from the real-aircraft flight stack and never talks to an autopilot.

    from aerosim.combat.battle import Battle
    b = Battle(seed=1); b.run(240.0); b.save("runs/dogfight/seed1")
"""
