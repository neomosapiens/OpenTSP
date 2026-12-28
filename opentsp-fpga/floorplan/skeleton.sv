// SPDX-License-Identifier: Apache-2.0
// Datapath skeleton for floorplan and timing probes: real widths, connectivity and pipeline stages; control is a stand-in.

module dr #(parameter W=1)(input clk,input [W-1:0] d,output [W-1:0] q);   // register that synthesis cannot merge
 genvar i; generate for(i=0;i<W;i=i+1) begin:g DFF f(.CLK(clk),.D(d[i]),.Q(q[i])); end endgenerate endmodule
module ram36 #(parameter W=36)(input clk,we,input [3:0] be,input [9:0] wa,ra,input [W-1:0] d,output [W-1:0] q);
 wire [35:0] o; assign q=o[W-1:0]; localparam F=(W==36);
 SDPX9B #(.READ_MODE(1'b1),.BIT_WIDTH_0(W),.BIT_WIDTH_1(W),.BLK_SEL_0(3'b000),.BLK_SEL_1(3'b000),.RESET_MODE("SYNC")) r(.CLKA(clk),.CEA(we),.CLKB(clk),.CEB(1'b1),.OCE(1'b1),.RESET(1'b0),
  .ADA(F?{wa[8:0],1'b1,be}:{wa,2'b11,be[1:0]}),.ADB(F?{ra[8:0],5'd0}:{ra,4'd0}),.BLKSELA(3'b000),.BLKSELB(3'b000),.DI({{(36-W){1'b0}},d}),.DO(o)); endmodule
module lane(input clk,input [15:0] x,z,output [85:0] t);                   // f16 product, aligned to units of 2^-48
 localparam W=86; wire [23:0] mp; wire [21:0] m=mp[21:0]; reg [5:0] e; reg s; reg [10:0] mx,mz; reg [5:0] e0; reg s0;
 reg [36:0] m1; reg [3:0] e1; reg s1; reg [W-1:0] m2; reg s2; reg [W-1:0] v; assign t=v;
 MULT12X12 #(.AREG_CLK("BYPASS"),.BREG_CLK("BYPASS"),.PREG_CLK("BYPASS"),.OREG_CLK("CLK0"),.OREG_CE("CE0"),.OREG_RESET("RESET0"),.MULT_RESET_MODE("SYNC")) u(.DOUT(mp),.A({1'b0,mx}),.B({1'b0,mz}),.CLK({1'b0,clk}),.CE(2'b11),.RESET(2'b00));
 always @(posedge clk) begin mx<={|x[14:10],x[9:0]}; mz<={|z[14:10],z[9:0]}; s0<=x[15]^z[15];
  e0<=(x[14:10]==0?5'd1:x[14:10])+(z[14:10]==0?5'd1:z[14:10])-6'd2; e<=e0; s<=s0;
  m1<={15'd0,m}<<e[3:0]; e1<=e[5:4]; s1<=s; m2<={49'd0,m1}<<{e1,4'd0}; s2<=s1; v<=s2?~m2:m2; end
endmodule
module norm(input clk,input [85:0] a5,output reg [31:0] y);
 localparam W=86; reg [W-1:0] g,n1,n2; reg sg,s1,s2; reg [6:0] lz,l2; integer j;
 always @(posedge clk) begin sg<=a5[W-1]; g<=a5[W-1]?-a5:a5; n1<=g; s1<=sg; lz<=W-1; for(j=0;j<W;j=j+1) if(g[j]) lz<=W-1-j;
  n2<=n1<<lz; l2<=lz; s2<=s1; y<={s2,8'd164-{1'b0,l2},n2[W-2-:23]}+(n2[W-25]&(|n2[W-26:0]|n2[W-24])); end endmodule
module tile(input clk,input [255:0] ci,input [35:0] ing,input [255:0] bus,input [31:0] res,output [31:0] sb,output [85:0] psum);
 wire [255:0] c; dr #(256) cr(clk,ci,c);
 wire [39:0] sra=c[39:0],swa=c[79:40]; wire [43:0] mra=c[123:80],mwa=c[167:124]; wire [3:0] swe=c[171:168],mwe=c[175:172];
 wire [7:0] msel=c[183:176]; wire [11:0] ssel=c[195:184]; wire [8:0] wra=c[204:196],wwa=c[213:205]; wire [1:0] wwe=c[215:214]; wire wbs=c[216],xl=c[217],xs=c[218];
 wire [3:0] rl=c[222:219]; wire [1:0] vs=c[224:223]; wire va=c[225],vb=c[226]; wire [3:0] vr=c[230:227]; wire [7:0] rot=c[238:231]; reg [143:0] opr;
 reg [143:0] swd; wire [143:0] srd; reg [143:0] op,mwd,mrd,mrh; reg [3:0] mwe1; reg [43:0] mwa1; reg [7:0] seg;
 genvar b,k,l;
 generate for(b=0;b<4;b=b+1) begin:srf for(k=0;k<2;k=k+1) begin:h
   ram36 #(18) m(clk,swe[b],4'hf,swa[10*b+:10],sra[10*b+:10],swd[36*b+18*k+:18],srd[36*b+18*k+:18]); end end
 for(b=0;b<4;b=b+1) begin:mem wire [107:0] q; for(k=0;k<3;k=k+1) begin:s
   ram36 #(36) m(clk,mwe1[b]&(mwa1[11*b+9+:2]==k),4'hf,{1'b0,mwa1[11*b+:9]},{1'b0,mra[11*b+:9]},mwd[36*b+:36],q[36*k+:36]); end
   always @(posedge clk) begin mrd[36*b+:36]<=seg[2*b+:2]==0?q[35:0]:seg[2*b+:2]==1?q[71:36]:q[107:72]; mwd[36*b+:36]<=op[36*msel[2*b+:2]+:36]; seg[2*b+:2]<=mra[11*b+9+:2]; end end
 endgenerate
 always @(posedge clk) begin op<=srd; for(int i=0;i<4;i=i+1) opr[36*i+:36]<=op[36*rot[2*i+:2]+:36]; mwa1<=mwa; mwe1<=mwe; mrh<=mrd; end
 // matrix weights: two banks of one f16 row; activation registers; four product lanes
 wire [143:0] wq; reg [63:0] w,x0,x1; reg [143:0] wwd; reg [1:0] wwe1; reg [8:0] wwa1;
 generate for(k=0;k<4;k=k+1) begin:wst ram36 #(36) m(clk,wwe1[k/2],4'hf,{1'b0,wwa1},{1'b0,wra},wwd[36*k+:36],wq[36*k+:36]); end endgenerate
 wire [343:0] pr; reg [85:0] p0,p1,ps; assign psum=ps;
 always @(posedge clk) begin wwd<=opr; wwe1<=wwe; wwa1<=wwa; w<=wbs?{wq[139:108],wq[103:72]}:{wq[67:36],wq[31:0]}; if(xl) begin x1<={opr[67:36],opr[31:0]}; end if(xs) x0<=x1;
  p0<=pr[85:0]+pr[171:86]; p1<=pr[257:172]+pr[343:258]; ps<=p0+p1; end
 generate for(l=0;l<4;l=l+1) begin:ln lane u(clk,{x0[32+8*l+:8],x0[8*l+:8]},{w[32+8*l+:8],w[8*l+:8]},pr[86*l+:86]); end endgenerate
 // accumulator results: one f32 per lane, collected into four byte planes
 reg [127:0] acc; reg [31:0] rr; reg [3:0] rl1;
 always @(posedge clk) begin rr<=res; rl1<=rl; for(int i=0;i<4;i=i+1) if(rl1[i]) {acc[96+8*i+:8],acc[64+8*i+:8],acc[32+8*i+:8],acc[8*i+:8]}<=rr; end
 // one vector lane (f32 adder only) serving four architectural lanes
 reg [127:0] va_,vb_,vo; reg [31:0] a1,b1; wire [31:0] y; reg [3:0] vr1; fa f(clk,a1,b1,y); wire [127:0] opd={opr[139:108],opr[103:72],opr[67:36],opr[31:0]};
 always @(posedge clk) begin if(va) va_<=opd; if(vb) vb_<=opd; vr1<=vr; a1<={va_[96+8*vs+:8],va_[64+8*vs+:8],va_[32+8*vs+:8],va_[8*vs+:8]}; b1<={vb_[96+8*vs+:8],vb_[64+8*vs+:8],vb_[32+8*vs+:8],vb_[8*vs+:8]};
  for(int i=0;i<4;i=i+1) if(vr1[i]) {vo[96+8*i+:8],vo[64+8*i+:8],vo[32+8*i+:8],vo[8*i+:8]}<=y; end
 // cross-lane select: this tile's four output bytes out of the 32-byte bus
 reg [31:0] sbr; assign sb=sbr; reg [31:0] mapr,m2; reg [31:0] sx; reg [255:0] sm;
 always @(posedge clk) begin sbr<=opr[31:0]; mapr<=opr[67:36]; m2<=mapr; for(int i=0;i<4;i=i+1) begin for(int j=0;j<8;j=j+1) sm[64*i+8*j+:8]<=bus[8*(4*j+mapr[8*i+:2])+:8]; sx[8*i+:8]<=sm[64*i+8*m2[8*i+2+:3]+:8]; end end
 // stream register write ports
 reg [11:0] ss1; reg [35:0] in1; always @(posedge clk) begin ss1<=ssel; in1<=ing; for(int i=0;i<4;i=i+1) case(ss1[3*i+:3])
  0:swd[36*i+:36]<=mrh[35:0]; 1:swd[36*i+:36]<=mrh[71:36]; 2:swd[36*i+:36]<=mrh[107:72]; 3:swd[36*i+:36]<=mrh[143:108];
  4:swd[36*i+:36]<={ss1[3:0],vo[32*i+:32]}; 5:swd[36*i+:36]<={ss1[3:0],sx}; 6:swd[36*i+:36]<={ss1[3:0],acc[32*i+:32]}; 7:swd[36*i+:36]<=in1; endcase end
endmodule
module top(input clk,si,output reg so);
 (* keep *) reg [255:0] fe; reg [287:0] dd; reg [17:0] fa_; always @(posedge clk) begin fe<={fe[254:0],si^fe[255]}; dd<={dd[286:0],si^fe[7]}; fa_<=fa_+1; end
 wire [287:0] fq; wire [31:0] res; reg [31:0] r1; wire [255:0] sb; wire [687:0] ps; genvar h,t,k;
 generate for(k=0;k<8;k=k+1) begin:fifo ram36 #(36) m(clk,fa_[0],4'hf,fa_[9:0],fa_[17:8],dd[36*k+:36],fq[36*k+:36]); end endgenerate
 wire [255:0] hub; dr #(256) hr(clk,sb,hub); wire [171:0] hs;
 generate for(h=0;h<2;h=h+1) begin:hf wire [255:0] ch,bh; wire [143:0] i1; dr #(256) c1(clk,fe,ch); dr #(256) b1(clk,hub,bh); dr #(144) ir(clk,fq[144*h+:144],i1);
   wire [31:0] rh; dr #(32) r_(clk,r1,rh); wire [511:0] bp; wire [511:0] cp; wire [63:0] rp;
   for(k=0;k<2;k=k+1) begin:pr dr #(256) b2(clk,bh,bp[256*k+:256]); dr #(256) c2(clk,ch,cp[256*k+:256]); dr #(32) r2(clk,rh,rp[32*k+:32]); end
   for(t=0;t<4;t=t+1) begin:tl wire [35:0] i2; dr #(36) j(clk,i1[36*t+:36],i2);
     tile u(clk,cp[256*(t/2)+:256],i2,bp[256*(t/2)+:256],rp[32*(t/2)+:32],sb[128*h+32*t+:32],ps[86*(4*h+t)+:86]); end
   reg [85:0] a0,a1,a2; assign hs[86*h+:86]=a2; always @(posedge clk) begin a0<=ps[86*(4*h)+:86]+ps[86*(4*h+1)+:86]; a1<=ps[86*(4*h+2)+:86]+ps[86*(4*h+3)+:86]; a2<=a0+a1; end end endgenerate
 reg [85:0] tot; wire [31:0] n; norm nn(clk,tot,n); reg [31:0] ac[0:63]; reg [31:0] ar; wire [31:0] ay; reg [5:0] ap; fa af(clk,ar,n,ay);
 always @(posedge clk) begin tot<=hs[85:0]+hs[171:86]; ap<=ap+1; ar<=ac[ap]; ac[ap+6'd7]<=ay; r1<=ay; so<=^r1; end
endmodule

// One f32 adder lane (guard, round and sticky; no special values).
module fa(input clk, input [31:0] a,b, output reg [31:0] y);
 wire sw=b[30:0]>a[30:0]; reg [31:0] l,s; reg [7:0] d; reg [49:0] m; reg [7:0] e,e2,e3; reg sg,sg2,sg3,sub; reg [23:0] lm; reg [27:0] r,n; reg st; reg [4:0] z; integer i;
 always @(posedge clk) begin l<=sw?b:a; s<=sw?a:b; d<=(sw?b[30:23]-a[30:23]:a[30:23]-b[30:23]);
  m<={1'b1,s[22:0],26'd0}>>(d>49?49:d); lm<={1'b1,l[22:0]}; e<=l[30:23]; sg<=l[31]; sub<=l[31]^s[31];
  r<=sub?{1'b0,lm,3'd0}-{1'b0,m[49:24],|m[23:0]}:{1'b0,lm,3'd0}+{1'b0,m[49:24],|m[23:0]}; e2<=e; sg2<=sg;
  z=0; for(i=0;i<28;i=i+1) if(r[i]) z=27-i; n<=r<<z; e3<=e2+1-z; sg3<=sg2;
  y<={sg3,e3,n[26:4]}+(n[3]&(|n[2:0]|n[4])); end endmodule
