VISAR ghost fringes remove tool
===============================

Sometimes, in shock experiments you get an interference between the
surface you want to measure the velocity (i.e. the shock or a reflective
interface) and a rear window.

In the image below you can see (highlighted by the rectangle) the region
in which the ghost fringes appear. For this image we're not interested
in the vertical fringes but we want to highlight the "moving ones" i.e.
the real signal that has been partially hided by the ghosts.

<img src="ghost1.png"/>


In this case you can use the **Ghost fringes** window under the
**Analysis** menu. (The **Visar** window can also do it by itself: the
**ghost** check box of each VISAR, in its **Settings** tab.)

Open the reference and the shot image and choose them in the
combo-boxes. Show the region (**region** in the toolbar) and put it
where the ghost fringes are: the fringes are removed only inside it.

You need to provide the interfringe [px] and the angle of the ghost
fringes. Alternatively you can hit the button <img src="refresh2.png" width="20"/>,
which guesses them from the Fourier transform of the region of the
reference (if it can't find the good interfringe you can either change
the "weight" spin box, < 0 for lower frequencies and > 0 for higher
ones, or select a different region). Pay attention that the angle is 0˚
(or 180˚) for vertical fringes and 90˚ (or -90˚) for horizontal fringes.

Hit the **Calculate** button and you will see your ghost fringes disappear
and enhance your signal fringes: the result is a new image, `deghost`
(with **Erase previous** it replaces the previous one). You can see below
the filtered image.

<img src="ghost2.png"/>

Now you can proceed and analyze the `deghost` image (as the shot) with
the **Visar** tool.
