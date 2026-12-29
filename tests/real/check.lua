local function fib(n) if n < 2 then return n end return fib(n-1) + fib(n-2) end
print(fib(24), string.format("%.10f", math.sin(1) * math.pi), 7 // 2, 7.5 % 2, 1 << 40)
local t = {} for i = 1, 5000 do t[i] = (i * 7919) % 5003 end table.sort(t)
print(#t, t[1], t[2500], t[5000], table.concat(t, ",", 1, 10))
print(("hello world"):gsub("o", "0"), ("x=1, y=22"):match("y=(%d+)"), select("#", ("a b c"):byte(1, -1)))
print(pcall(error, "boom"), tostring(1e15), 2^53, math.maxinteger, math.mininteger)
local co = coroutine.wrap(function() for i = 1, 3 do coroutine.yield(i * i) end end) print(co(), co(), co())
local mt = setmetatable({}, {__index = function(_, k) return k .. "!" end, __call = function(_, a) return a * 2 end}) print(mt.hey, mt(21))
