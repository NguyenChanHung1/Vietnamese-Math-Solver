// Stand-in for the helpers of AoPS's cse5 module that MATH's [asy] figures use.
pen pathpen = currentpen;
pen pointpen = currentpen;

path D(path g, pen p = pathpen, arrowbar arrow = None) { draw(g, p, arrow); return g; }
pair D(pair P, pen p = pointpen) { dot(P, p); return P; }
path CR(pair c, real r) { return circle(c, r); }
pair IP(path p, path q) { return intersectionpoint(p, q); }
pair OP(path p, path q) { pair[] x = intersectionpoints(p, q); return x[x.length - 1]; }
pair MP(string s, pair P, pair d = (0, 0), pen p = currentpen) { label("$" + s + "$", P, d, p); return P; }
