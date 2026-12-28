create_clock -name sys_clk -period 20 [get_ports {sys_clk}]
create_clock -name tck_pad_i -period 40 [get_ports {tck_pad_i}]
create_clock -name memory_clk -period 2.5 [get_nets {memory_clk}]
create_clock -name clk -period 10 [get_pins {u_ddr3/gw3_top/u_ddr_phy_top/fclkdiv/CLKOUT}]
create_clock -name clk100 -period 10 [get_nets {clk100}]
set_clock_groups -asynchronous -group [get_clocks {clk100}] -group [get_clocks {sys_clk clk}] -group [get_clocks {tck_pad_i}] -group [get_clocks {memory_clk}]

report_timing -setup -from_clock [get_clocks {clk}] -to_clock [get_clocks {sys_clk}] -max_paths 32
report_timing -setup -from_clock [get_clocks {sys_clk}] -to_clock [get_clocks {clk}] -max_paths 32
report_route_congestion -max_grids 32
report_timing -setup -max_paths 50
