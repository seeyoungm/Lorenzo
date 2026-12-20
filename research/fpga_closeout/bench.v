module bench;
reg clk=0;
reg [63:0] xin=0;
reg [63:0] x;
wire [3:0] y;
reg [3:0] expected, previous;
integer f, p, count=0;
reg [2047:0] path;
top dut(clk,xin,y);
task tick;
  begin #5;clk=1;#5;clk=0;#1;end
endtask
initial begin
 if (!$value$plusargs("vectors=%s", path)) $fatal(1,"missing path");
 f=$fopen(path,"r");
 if (!f) $fatal(1,"cannot open vectors");
 p=$fscanf(f,"%h %h",x,expected);
 while (p==2) begin
  xin=x;
  tick;
  if (count && y!==previous) $fatal(1,"row %d expected %h got %h",count-1,previous,y);
  previous=expected;
  count=count+1;
  p=$fscanf(f,"%h %h",x,expected);
 end
 tick;
 if (y!==previous) $fatal(1,"last expected %h got %h",previous,y);
 if (count!=6276) $fatal(1,"unexpected vector count %d",count);
 $display("PASS %d vectors", count);
 $finish;
end
endmodule
