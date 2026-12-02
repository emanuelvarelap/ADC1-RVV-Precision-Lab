`timescale 1ns/1ps

module tb_rv32i_soc #(
	parameter ACCELERATOR_TEST = 0
);
	localparam integer BIT_PERIOD_NS = 8670;

	reg clk = 1'b0;
	reg btn1 = 1'b0;
	reg [31:0] cycle_count;
	reg [31:0] checksum;
	wire [5:0] leds_n;
	wire uart_tx;

	always #18.5185 clk = ~clk;

	tang_nano_9k_rv32i dut (
		.clk(clk),
		.btn1(btn1),
		.leds_n(leds_n),
		.uart_tx(uart_tx)
	);

	task receive_uart_byte;
		output [7:0] received;
		integer bit_index;
		begin
			@(negedge uart_tx);
			#(BIT_PERIOD_NS + BIT_PERIOD_NS/2);
			for (bit_index = 0; bit_index < 8; bit_index = bit_index + 1) begin
				received[bit_index] = uart_tx;
				#BIT_PERIOD_NS;
			end
			if (uart_tx !== 1'b1)
				$fatal(1, "UART stop bit was not high");
		end
	endtask

	task expect_uart_byte;
		input [7:0] expected;
		reg [7:0] received;
		begin
			receive_uart_byte(received);
			if (received !== expected)
				$fatal(1, "UART byte mismatch: received %02x expected %02x", received, expected);
		end
	endtask

	task expect_prefix;
		input [239:0] expected;
		input integer byte_count;
		integer byte_index;
		begin
			for (byte_index = byte_count - 1; byte_index >= 0; byte_index = byte_index - 1)
				expect_uart_byte(expected[byte_index*8 +: 8]);
		end
	endtask

	task receive_hex32;
		output [31:0] value;
		integer digit_index;
		reg [7:0] ascii_digit;
		reg [3:0] digit;
		begin
			value = 32'b0;
			for (digit_index = 0; digit_index < 8; digit_index = digit_index + 1) begin
				receive_uart_byte(ascii_digit);
				if (ascii_digit >= "0" && ascii_digit <= "9")
					digit = ascii_digit - "0";
				else if (ascii_digit >= "A" && ascii_digit <= "F")
					digit = ascii_digit - "A" + 10;
				else
					$fatal(1, "Invalid hexadecimal UART digit: %02x", ascii_digit);
				value = {value[27:0], digit};
			end
		end
	endtask

	initial begin
		if (ACCELERATOR_TEST &&
		    dut.dot4_signed_i8(32'h7f00_ff80, 32'hff80_0201) !== 32'hffff_feff)
			$fatal(1, "MAC4 signed INT8 lane test failed");

		repeat (5) @(posedge clk);
		btn1 = 1'b1;

		if (ACCELERATOR_TEST)
			expect_prefix("RV32I DOT4 CYCLES=0x", 20);
		else
			expect_prefix("RV32I GEMM 4x4 CYCLES=0x", 24);
		receive_hex32(cycle_count);
		expect_uart_byte(" ");
		expect_uart_byte("S");
		expect_uart_byte("U");
		expect_uart_byte("M");
		expect_uart_byte("=");
		expect_uart_byte("0");
		expect_uart_byte("x");
		receive_hex32(checksum);
		expect_uart_byte(8'h0a);

		if ((^cycle_count) === 1'bx || cycle_count == 0)
			$fatal(1, "Invalid rdcycle result: %08x", cycle_count);
		if (checksum !== 32'h0000_1350)
			$fatal(1, "GEMM checksum mismatch: %08x", checksum);
		if (ACCELERATOR_TEST) begin
			if (cycle_count >= 32'd11833)
				$fatal(1, "MAC4 did not beat scalar baseline: %0d cycles", cycle_count);
			if (dut.ram[8] !== 32'd90 || dut.ram[9] !== 32'd100 ||
			    dut.ram[10] !== 32'd110 || dut.ram[11] !== 32'd120 ||
			    dut.ram[12] !== 32'd202 || dut.ram[13] !== 32'd228 ||
			    dut.ram[14] !== 32'd254 || dut.ram[15] !== 32'd280 ||
			    dut.ram[16] !== 32'd314 || dut.ram[17] !== 32'd356 ||
			    dut.ram[18] !== 32'd398 || dut.ram[19] !== 32'd440 ||
			    dut.ram[20] !== 32'd426 || dut.ram[21] !== 32'd484 ||
			    dut.ram[22] !== 32'd542 || dut.ram[23] !== 32'd600)
				$fatal(1, "Accelerated GEMM matrix result mismatch");
			if (dut.mac4_busy || !dut.mac4_done || dut.mac4_result !== 32'd600)
				$fatal(1, "MAC4 did not complete with the final dot product");
		end else begin
			if (dut.ram[32] !== 32'd90 || dut.ram[33] !== 32'd100 ||
			    dut.ram[34] !== 32'd110 || dut.ram[35] !== 32'd120 ||
			    dut.ram[36] !== 32'd202 || dut.ram[37] !== 32'd228 ||
			    dut.ram[38] !== 32'd254 || dut.ram[39] !== 32'd280 ||
			    dut.ram[40] !== 32'd314 || dut.ram[41] !== 32'd356 ||
			    dut.ram[42] !== 32'd398 || dut.ram[43] !== 32'd440 ||
			    dut.ram[44] !== 32'd426 || dut.ram[45] !== 32'd484 ||
			    dut.ram[46] !== 32'd542 || dut.ram[47] !== 32'd600)
				$fatal(1, "GEMM matrix result mismatch");
		end
		if (leds_n !== 6'b10_1010)
			$fatal(1, "LED result mismatch: leds_n=%b", leds_n);
		if (dut.cpu_trap)
			$fatal(1, "RV32I core trapped during the benchmark");

		if (ACCELERATOR_TEST)
			$display("PASS: RV32I DOT4 GEMM 4x4 cycles=%0d checksum=%08x", cycle_count, checksum);
		else
			$display("PASS: RV32I GEMM 4x4 cycles=%0d checksum=%08x", cycle_count, checksum);
		$finish;
	end

	initial begin
		#10000000;
		$fatal(1, "Timed out waiting for the cycle-count benchmark");
	end
endmodule
