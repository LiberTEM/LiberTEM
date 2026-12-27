[Bugfix] Correct scan rotation when guessing CoM parameters in the GUI
======================================================================

* Guessing the CoM parameters in the web GUI returned a wrong scan rotation if
  the current scan rotation was not zero and the guess changed :code:`flip_y`
  (:pr:`1870`).
