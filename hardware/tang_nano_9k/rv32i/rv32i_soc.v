module tang_nano_9k_rv32i #(
	parameter [15:0] CLKS_PER_BIT = 16'd234,
	parameter BTN_ACTIVE = 1'b0
) (
	input clk,
	input btn1,
	output [5:0] leds_n,
	output reg uart_tx
);
	localparam integer ROM_WORDS = 256;
	localparam [31:0] ROM_LIMIT = ROM_WORDS * 4;
	localparam [31:0] RAM_BASE = 32'h0000_1000;
	localparam [31:0] RAM_LIMIT = 32'h0000_1400;
	localparam [31:0] UART_TX_ADDR = 32'h1000_0000;
	localparam [31:0] UART_STATUS_ADDR = 32'h1000_0004;
	localparam [31:0] LED_ADDR = 32'h2000_0000;
	localparam [31:0] MAC4_A_ADDR = 32'h3000_0000;
	localparam [31:0] MAC4_B_ADDR = 32'h3000_0004;
	localparam [31:0] MAC4_CMD_ADDR = 32'h3000_0008;
	localparam [31:0] MAC4_STATUS_ADDR = 32'h3000_000c;
	localparam [31:0] MAC4_RESULT_ADDR = 32'h3000_0010;

	localparam [2:0] TX_IDLE = 3'd0;
	localparam [2:0] TX_START = 3'd1;
	localparam [2:0] TX_DATA = 3'd2;
	localparam [2:0] TX_DATA_LAST = 3'd3;
	localparam [2:0] TX_STOP = 3'd4;

	wire resetn = btn1 != BTN_ACTIVE;
	wire cpu_trap;
	wire mem_valid;
	wire mem_instr;
	wire mem_ready;
	wire [31:0] mem_addr;
	wire [31:0] mem_wdata;
	wire [3:0] mem_wstrb;
	wire [31:0] mem_rdata;
	wire [31:0] eoi;

	wire [31:0] mem_la_addr;
	wire mem_la_read;
	wire mem_la_write;
	wire [31:0] pcpi_rs1;
	wire [31:0] pcpi_rs2;
	wire [31:0] pcpi_insn;
	wire pcpi_valid;
	wire trace_valid;
	wire [35:0] trace_data;

	reg [31:0] rom [0:ROM_WORDS-1];
	reg [31:0] ram [0:255];
	reg [31:0] led_register;
	reg [7:0] tx_shift;
	reg [2:0] tx_bit_index;
	reg [15:0] tx_counter;
	reg [2:0] tx_state;
	reg [31:0] mac4_a;
	reg [31:0] mac4_b;
	reg [31:0] mac4_result;
	reg mac4_busy;
	reg mac4_done;

	wire rom_selected = mem_addr < ROM_LIMIT;
	wire ram_selected = mem_addr >= RAM_BASE && mem_addr < RAM_LIMIT;
	wire uart_tx_selected = mem_addr == UART_TX_ADDR;
	wire uart_status_selected = mem_addr == UART_STATUS_ADDR;
	wire led_selected = mem_addr == LED_ADDR;
	wire mac4_a_selected = mem_addr == MAC4_A_ADDR;
	wire mac4_b_selected = mem_addr == MAC4_B_ADDR;
	wire mac4_cmd_selected = mem_addr == MAC4_CMD_ADDR;
	wire mac4_status_selected = mem_addr == MAC4_STATUS_ADDR;
	wire mac4_result_selected = mem_addr == MAC4_RESULT_ADDR;
	wire uart_tx_write = !mem_instr && uart_tx_selected && |mem_wstrb;
	wire mac4_mmio_write = !mem_instr &&
		(mac4_a_selected || mac4_b_selected || mac4_cmd_selected) && |mem_wstrb;
	wire mac4_status_read = !mem_instr && mac4_status_selected && !(|mem_wstrb);
	wire [31:0] mac4_dot_result = dot4_signed_i8(mac4_a, mac4_b);

	assign mem_ready = !(uart_tx_write && tx_state != TX_IDLE) &&
		!(mac4_busy && (mac4_mmio_write || mac4_status_read));
	assign mem_rdata =
		rom_selected ? rom[mem_addr[9:2]] :
		ram_selected ? ram[mem_addr[9:2]] :
		uart_status_selected ? {31'b0, tx_state == TX_IDLE} :
		led_selected ? led_register :
		mac4_status_selected ? {30'b0, mac4_busy, mac4_done} :
		mac4_result_selected ? mac4_result : 32'b0;

	assign leds_n = ~led_register[5:0];

	initial begin
		$readmemh("firmware.hex", rom);
	end

	always @(posedge clk) begin
		if (!resetn) begin
			led_register <= 32'b0;
			uart_tx <= 1'b1;
			tx_shift <= 8'b0;
			tx_bit_index <= 3'b0;
			tx_counter <= 16'b0;
			tx_state <= TX_IDLE;
			mac4_a <= 32'b0;
			mac4_b <= 32'b0;
			mac4_result <= 32'b0;
			mac4_busy <= 1'b0;
			mac4_done <= 1'b0;
		end else begin
			if (mem_valid && mem_ready && !mem_instr) begin
				if (ram_selected) begin
					if (mem_wstrb[0])
						ram[mem_addr[9:2]][7:0] <= mem_wdata[7:0];
					if (mem_wstrb[1])
						ram[mem_addr[9:2]][15:8] <= mem_wdata[15:8];
					if (mem_wstrb[2])
						ram[mem_addr[9:2]][23:16] <= mem_wdata[23:16];
					if (mem_wstrb[3])
						ram[mem_addr[9:2]][31:24] <= mem_wdata[31:24];
				end

				if (led_selected && |mem_wstrb)
					led_register <= mem_wdata;

				if (mac4_a_selected && |mem_wstrb)
					mac4_a <= mem_wdata;

				if (mac4_b_selected && |mem_wstrb)
					mac4_b <= mem_wdata;

				if (mac4_cmd_selected && |mem_wstrb && mem_wdata[0]) begin
					mac4_busy <= 1'b1;
					mac4_done <= 1'b0;
				end

				if (uart_tx_write) begin
					tx_shift <= mem_wdata[7:0];
					tx_bit_index <= 3'b0;
					tx_counter <= CLKS_PER_BIT - 1'b1;
					tx_state <= TX_START;
					uart_tx <= 1'b0;
				end
			end

			if (mac4_busy) begin
				mac4_result <= mac4_dot_result;
				mac4_busy <= 1'b0;
				mac4_done <= 1'b1;
			end

			if (tx_state != TX_IDLE) begin
				if (tx_counter != 0) begin
					tx_counter <= tx_counter - 1'b1;
				end else begin
					tx_counter <= CLKS_PER_BIT - 1'b1;
					case (tx_state)
						TX_START: begin
							tx_state <= TX_DATA;
							uart_tx <= tx_shift[0];
							tx_shift <= {1'b0, tx_shift[7:1]};
							tx_bit_index <= 3'd1;
						end
						TX_DATA: begin
							if (tx_bit_index == 3'd7) begin
								tx_state <= TX_DATA_LAST;
								uart_tx <= tx_shift[0];
							end else begin
								uart_tx <= tx_shift[0];
								tx_shift <= {1'b0, tx_shift[7:1]};
								tx_bit_index <= tx_bit_index + 1'b1;
							end
						end
						TX_DATA_LAST: begin
							tx_state <= TX_STOP;
							uart_tx <= 1'b1;
						end
						TX_STOP: begin
							tx_state <= TX_IDLE;
							uart_tx <= 1'b1;
						end
						default: begin
							tx_state <= TX_IDLE;
							uart_tx <= 1'b1;
						end
					endcase
				end
			end
		end
	end

	function [31:0] dot4_signed_i8;
		input [31:0] a;
		input [31:0] b;
		reg signed [7:0] a0;
		reg signed [7:0] a1;
		reg signed [7:0] a2;
		reg signed [7:0] a3;
		reg signed [7:0] b0;
		reg signed [7:0] b1;
		reg signed [7:0] b2;
		reg signed [7:0] b3;
		reg signed [15:0] p0;
		reg signed [15:0] p1;
		reg signed [15:0] p2;
		reg signed [15:0] p3;
		begin
			a0 = a[7:0];
			a1 = a[15:8];
			a2 = a[23:16];
			a3 = a[31:24];
			b0 = b[7:0];
			b1 = b[15:8];
			b2 = b[23:16];
			b3 = b[31:24];
			p0 = a0 * b0;
			p1 = a1 * b1;
			p2 = a2 * b2;
			p3 = a3 * b3;
			dot4_signed_i8 = {{16{p0[15]}}, p0} +
				{{16{p1[15]}}, p1} +
				{{16{p2[15]}}, p2} +
				{{16{p3[15]}}, p3};
		end
	endfunction

	picorv32 #(
		.ENABLE_COUNTERS(1),
		.ENABLE_COUNTERS64(0),
		.ENABLE_REGS_DUALPORT(0),
		.COMPRESSED_ISA(0),
		.ENABLE_MUL(0),
		.ENABLE_DIV(0),
		.ENABLE_IRQ(0),
		.ENABLE_TRACE(0),
		.PROGADDR_RESET(32'h0000_0000),
		.STACKADDR(RAM_LIMIT)
	) cpu (
		.clk(clk),
		.resetn(resetn),
		.trap(cpu_trap),
		.mem_valid(mem_valid),
		.mem_instr(mem_instr),
		.mem_ready(mem_ready),
		.mem_addr(mem_addr),
		.mem_wdata(mem_wdata),
		.mem_wstrb(mem_wstrb),
		.mem_rdata(mem_rdata),
		.mem_la_read(mem_la_read),
		.mem_la_write(mem_la_write),
		.mem_la_addr(mem_la_addr),
		.mem_la_wdata(),
		.mem_la_wstrb(),
		.pcpi_valid(pcpi_valid),
		.pcpi_insn(pcpi_insn),
		.pcpi_rs1(pcpi_rs1),
		.pcpi_rs2(pcpi_rs2),
		.pcpi_wr(1'b0),
		.pcpi_rd(32'b0),
		.pcpi_wait(1'b0),
		.pcpi_ready(1'b0),
		.irq(32'b0),
		.eoi(eoi),
		.trace_valid(trace_valid),
		.trace_data(trace_data)
	);
endmodule
