#!/bin/bash

julia floyd-warshall/bench.jl
julia connected-components/bench.jl
julia transitive-reduction/bench.jl
julia transitive-closure/bench.jl