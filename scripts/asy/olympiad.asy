// Stand-in for the helpers of AoPS's olympiad module that MATH's [asy] figures use (written for this
// project from the geometric definitions; AoPS loads its own module for every figure).
pair origin = (0, 0);
real markscalefactor = 0.03;

path rightanglemark(pair A, pair B, pair C, real s = 8)
{
  pair P = B + s * markscalefactor * unit(A - B);
  pair R = B + s * markscalefactor * unit(C - B);
  return P--(P + R - B)--R;
}

path anglemark(pair A, pair B, pair C, real t = 8 ... real[] radii)
{
  real a = degrees(A - B), c = degrees(C - B);
  if (c < a) c += 360;
  return arc(B, t * markscalefactor, a, c);
}

pair foot(pair P, pair A, pair B)
{
  pair u = unit(B - A);
  return A + dot(P - A, u) * u;
}

pair waypoint(path g, real t) { return relpoint(g, t); }

pair incenter(pair A, pair B, pair C)
{
  real a = abs(B - C), b = abs(C - A), c = abs(A - B);
  return (a * A + b * B + c * C) / (a + b + c);
}

real inradius(pair A, pair B, pair C)
{
  real a = abs(B - C), b = abs(C - A), c = abs(A - B), s = (a + b + c) / 2;
  return sqrt((s - a) * (s - b) * (s - c) / s);
}

path incircle(pair A, pair B, pair C) { return circle(incenter(A, B, C), inradius(A, B, C)); }

pair circumcenter(pair A, pair B, pair C)
{
  pair b = B - A, c = C - A;
  real d = 2 * (b.x * c.y - b.y * c.x);
  return A + ((c.y * dot(b, b) - b.y * dot(c, c)) / d, (b.x * dot(c, c) - c.x * dot(b, b)) / d);
}

path circumcircle(pair A, pair B, pair C) { pair O = circumcenter(A, B, C); return circle(O, abs(A - O)); }
pair centroid(pair A, pair B, pair C) { return (A + B + C) / 3; }
pair orthocenter(pair A, pair B, pair C) { return A + B + C - 2 * circumcenter(A, B, C); }

// n short ticks across the middle of g (marks equal segments)
picture pathticks(path g, int n = 1, real r = .5, real spacing = 6, real s = 8, pen p = currentpen)
{
  picture pic;
  real L = arclength(g), t0 = arctime(g, r * L);
  pair P = point(g, t0), u = unit(dir(g, t0)), v = (-u.y, u.x);
  real h = s * markscalefactor, gap = spacing * markscalefactor;
  for (int i = 0; i < n; ++i) {
    pair Q = P + (i - (n - 1) / 2) * gap * u;
    draw(pic, (Q - h * v)--(Q + h * v), p);
  }
  return pic;
}
