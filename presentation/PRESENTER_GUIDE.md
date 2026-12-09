# Presenter guide: SCE-672 Phase 5 (5 minutes, 7 pages)

Open `index.html` in Chrome. A start screen appears: click anywhere (or press any key) and the deck opens in full screen.
If full screen ever fails, press **F**, click the ⛶ button at the bottom right, or press **F11**. The slide always scales to fit the screen.
Every animation plays by itself. Use the **right arrow** to go to the next slide.
**R** replays the current slide. **N** shows the speaker notes on screen.

Timing plan: about 50 seconds per slide. That gives 5 minutes in total.

---

## Five words you must own

Say these in your own words. Everything else in the talk is built on them.

| Word | What it is | How to say it |
|---|---|---|
| **x** | The state: D, s, y2, y3 | "What the filter is estimating: depth to the tags, how far I drove, and where Tag 2 and Tag 3 are left and right." |
| **P** | Covariance of x | "How sure the filter is. Its diagonal gives the sigma of each state. Small P means confident." |
| **e** | Innovation | "The surprise: the bearing the camera measured minus the bearing I expected." |
| **S** | Innovation variance | "How big the surprise should be: my own uncertainty plus the camera noise R." |
| **K** | Kalman gain | "How much I trust this one reading. Big S from my side means big K: trust the camera." |
| **d²** | Gate | "e squared over S. If it is above 3.84, the reading is an outlier and I reject it." |

Units: D, s, y in metres; bearings in radians (mrad = milliradian = 0.001 rad).

---

## Slide 1: Purpose (about 30 s)

**Say:**
> "Good morning. My project is Phase 5: mapping three tags from one range.
> The goal is to find where three fixed tags are, and the distances between them,
> using a RoboMaster EP with only one ToF range, one odometry reading and camera bearings.
> A Kalman filter combines the three.
> I will answer the four questions: the arena, how prediction and correction work,
> how P changes, and what happens to every variable. Then I show the real results."

---

## Slide 2: Q4, the arena (about 50 s)

Point at the photo on the left, then the 3D replay, then the numbers.

**Say:**
> "This is the real arena. The robot starts at (0, 0) facing Tag 1.
> The three tags are on one flat board, square to the path.
> The ToF measures the range to the board once. The depth D is 1.90 metres, and the tape also says 1.900.
> Then the robot drives straight half of that, 0.95 metres, on odometry.
> Tag 2 is 454 millimetres to the left and Tag 3 is 351 millimetres to the right.
>
> The frame: the origin is the camera at the start. x points through Tag 1, y to the left.
> The ToF sensor is 95 millimetres ahead of the lens, so D equals r plus dx.
>
> The two camera pictures show the same tags from the start and from halfway.
> At halfway the angles are wider. Seeing the tags from two places is what lets the filter find depth.
>
> The state is four numbers: D, s, y2 and y3. Tag 1 is at (D, 0), so it needs no state of its own."

---

## Slide 3: Q3, prediction and correction (about 60 s)

The rows light up one by one. Read each row from left to right: the name, what it means, then the yellow number.

**Say:**
> "Every bearing goes through the same loop. I show it with the very first bearing of Tag 2.
>
> **Predict.** The tags do not move, so I keep x and P. Q is zero. My guess for Tag 2 is 447 millimetres, with a loose sigma of 300.
>
> **One.** From that guess I expect the camera to see 13.24 degrees.
> **Two.** The camera measured 13.70 degrees, so the surprise e is 8.1 milliradians.
> **Three.** S says how big the surprise should be. My guess is loose, so S is large and a big surprise is normal.
> **Four.** d squared is 0.003, far below 3.84, so the reading is accepted.
> **Five.** The gain K is 2 metres per radian: I trust the camera.
> **Six.** The estimate moves from 447 to 463 millimetres.
> **Seven.** Sigma drops from 300 to 5.7 millimetres.
>
> Then the next bearing comes. This loop runs 80 times. S is one number, so no matrix is inverted."

---

## Slide 4: Q1, how is P changing? (about 60 s)

The chart draws itself. The four boxes on the right light up as the cursor passes each point.

**Say:**
> "This is the square root of the diagonal of P: the sigma of each state, on a log scale.
>
> **One.** The first bearing of each tag drops its sigma from 300 millimetres to about 5 millimetres in one step.
> The camera is much more precise than my first guess.
>
> **Two.** During the 40 start frames, the tags keep improving slowly.
> But sigma D and sigma s stay flat. From one place, a bearing only sees y over D. It cannot see depth.
>
> **Three.** At halfway I have a second viewpoint. Two viewpoints fix the ratio of D to s.
> Now sigma D and sigma s drop too. The bearings are correcting the ToF and the odometry.
>
> And P never grows. Each correction subtracts K S K transpose, which is positive."

Final values to quote: σD 11.5 mm (started at 14.3), σs 5.8 mm (started at 9.5), σy2 3.0 mm, σy3 2.3 mm.

---

## Slides 5 and 6: Q2, P, S and all the other variables (about 60 s, two pages)
Page 5 shows x and S. Page 6 shows K and d². Press the right arrow after you finish x and S.

Four panels light up one after another. Each has a yellow **Theory** line: read it first, then point at the labels on the chart.

**Say:**
> "For each variable, the yellow line is what theory says, and the chart shows the filter doing it.
>
> **State x, top left.** Each strip is the error of one state, with a band of plus or minus two sigma taken from P.
> Theory says the error stays inside the band and the band shrinks.
> The tags lock on at the first bearing. The D and s bands shrink only at halfway: the odometry error falls from 12 to 4 millimetres. D moves by about 9 millimetres there but stays inside its band, which is what the band allows.
>
> **S, top right.** Theory: S equals H P bar H transpose plus R, so as P shrinks, S falls to R.
> It starts at 150 milliradians because my guess is loose, then sits on the camera noise, 2.3. Halfway gives a small bump: new geometry.
>
> **K, bottom left.** Theory: K equals P bar H transpose over S, so it shrinks as P shrinks.
> The chart plots the size of K; the gain for D is negative, so I show its size. It is about 2 at the first bearing, then each frame adds less. At halfway, D and s get a gain for the first time.
>
> **d squared, bottom right.** Theory: mean 1, and 5 percent above 3.84.
> Over all 80 readings the mean is 1.01. Over the accepted ones it is 0.83, and theory for accepted only is about 0.76. 3 of 80 rejected, where theory expects 4. So the noise values from calibration are honest."

---

## Slide 7: Real results (about 40 s)

The numbers count up.

**Say:**
> "Finally, the real robot. I ran five trials. The tape was measured only after the estimates were locked.
> Tags 1 to 2: 457.3 against 454.0, mean absolute error 3.3 millimetres.
> Tags 1 to 3: 337.6 against 351.0, 13.4 millimetres.
> Tags 2 to 3: 794.9 against 801.0, 6.1 millimetres.
> That is between 0.7 and 3.8 percent.
>
> In each pair, all five signed errors have the same sign.
> So what is left is a small systematic error, not random noise. More frames would not remove it.
> Thank you."

---

## Expected questions and answers

**Q: Why is Q zero? Why no motion model?**
A: The state is the tag positions plus D and s. The tags do not move, and D and s are fixed numbers for one trial.
Nothing changes between bearings, so the prediction keeps x and P unchanged.

**Q: Why relative bearings (Tag i minus Tag 1) and not absolute bearings?**
A: The robot heading is not perfectly known. Subtracting Tag 1 cancels the heading error, because it is common to both tags.

**Q: Why scalar updates? Why not update with all bearings at once?**
A: Each bearing is one number, so S is one number and K is P H transpose divided by S.
No matrix inverse is needed. It is also simpler to gate each reading on its own.

**Q: Where does R come from?**
A: From calibration before the trials. The robot was parked at halfway for at least 200 frames, and I took the spread of the relative bearing.
sigma_rel came out 2.3 milliradians. I never tuned it on the trial errors.

**Q: Where do sigma_r and sigma_s come from?**
A: The ToF was calibrated at 3 distances with 50 readings each: sigma_r is 14.3 mm.
The odometry was calibrated with 3 drives of about D/2: sigma_s is 9.5 mm.

**Q: How did you start the filter? What is P0?**
A: D starts at the ToF value and s at the odometry value. y2 and y3 start from the first halfway frame: y = (D minus s) times tan z.
P0 is diagonal: sigma_r squared, sigma_s squared, and 0.3 m squared for each tag, a loose guess.

**Q: Why does sigma D not drop at the start?**
A: From one place the camera measures only an angle, so it knows y over D but not D itself.
You need a second viewpoint at a known distance s to separate them.

**Q: What does the gate 3.84 mean?**
A: It is the 95 percent value of a chi-square with one degree of freedom.
A correct reading crosses it only 5 percent of the time, so anything above it is treated as an outlier.

**Q: How do you know the filter is consistent?**
A: The mean d squared should be about 1. In the replay it is 0.83, and about 5 percent of readings are rejected, as theory says.

**Q: How do you get the distances between tags from the state?**
A: Tag 1 is at (D, 0), Tag 2 at (D, y2), Tag 3 at (D, y3). So d12 is |y2|, d13 is |y3| and d23 is y2 minus y3.
Their sigmas come from P with the same Jacobian.

**Q: Slides 3 to 6 say "simulated replay". Why not real data?**
A: The replay uses my real arena: taped D, taped tag spacing and my calibrated noise values. It runs the exact same filter code.
It lets me show every internal variable clearly, with a known truth to compare against. The real results are on the last slide, unchanged.

**Q: Did the halfway readings work on the real robot?**
A: Honest answer: on the real robot, most halfway readings were rejected by the gate.
The start and halfway geometry disagree by a systematic error of about 5 milliradians.
D matches the tape, so the ToF is fine. The likely cause is lens distortion, which grows at the wider halfway angles.
So the real results rely mostly on the start bearings, the ToF and the odometry.
The next step is to calibrate the camera with more points and a distortion term.

**Q: Why are the errors systematic?**
A: Each pair keeps one sign in all five trials. Random noise would change sign.
A small fixed error, such as the camera focal length or lens distortion, would do this.

**Q: What are the 95 percent ellipses (K29)?**
A: From the 2 by 2 block of P for each tag, scaled by 2.45 (the square root of 5.99).
They are long along x and narrow along y, because a bearing fixes the side position better than the depth.

**Q: What would you improve?**
A: Calibrate the lens distortion, then the halfway frames would pass the gate.
Those frames would then correct D and s on the real robot too, as the replay shows.

---

## If you get lost

Read the caption under the chart on the screen. Each caption is one full sentence that answers the slide's question.
Press **N** to see the speaker notes for that slide.
