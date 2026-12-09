#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#
# SPDX-License-Identifier: GPL-3.0
#
# GNU Radio Python Flow Graph
# Title: GNU Radio reference receiver: FM Demod (50 us) and WBFM Receive (75 us)
# Author: Tehniyat & Arshi
# Description: Same HackRF recording through GNU Radio's FM blocks, to compare with our receiver
# GNU Radio version: 3.10.12.0

from gnuradio import analog
import math
from gnuradio import blocks
import pmt
from gnuradio import filter
from gnuradio.filter import firdes
from gnuradio import gr
from gnuradio.fft import window
import sys
import signal
from argparse import ArgumentParser
from gnuradio.eng_arg import eng_float, intx
from gnuradio import eng_notation
import threading




class wbfm_reference_grc(gr.top_block):

    def __init__(self):
        gr.top_block.__init__(self, "GNU Radio reference receiver: FM Demod (50 us) and WBFM Receive (75 us)", catch_exceptions=True)
        self.flowgraph_started = threading.Event()

        ##################################################
        # Variables
        ##################################################
        self.samp_rate = samp_rate = 2e6
        self.recording = recording = "live_106.2MHz_130215"
        self.quad_rate = quad_rate = 500e3
        self.folder = folder = "/Users/tehniatayub/Desktop/radio_detective/outputs"

        ##################################################
        # Blocks
        ##################################################

        self.freq_xlating_fir_filter_xxx_0 = filter.freq_xlating_fir_filter_ccf(4, firdes.low_pass(1, samp_rate, 120e3, 20e3), 250e3, samp_rate)
        self.blocks_interleaved_char_to_complex_0 = blocks.interleaved_char_to_complex(False,128)
        self.blocks_file_source_0 = blocks.file_source(gr.sizeof_char*1, '/Users/tehniatayub/Desktop/radio_detective/outputs/live/live_106.2MHz_130215.bin', False, 0, 0)
        self.blocks_file_source_0.set_begin_tag(pmt.PMT_NIL)
        self.blocks_file_sink_wbfm75 = blocks.file_sink(gr.sizeof_float*1, folder + "/gnuradio/" + recording + "_gr_wbfm75.f32", False)
        self.blocks_file_sink_wbfm75.set_unbuffered(False)
        self.blocks_file_sink_mpx = blocks.file_sink(gr.sizeof_float*1, folder + "/gnuradio/" + recording + "_gr_mpx.f32", False)
        self.blocks_file_sink_mpx.set_unbuffered(False)
        self.blocks_file_sink_fm50 = blocks.file_sink(gr.sizeof_float*1, folder + "/gnuradio/" + recording + "_gr_fm50.f32", False)
        self.blocks_file_sink_fm50.set_unbuffered(False)
        self.analog_wfm_rcv_0 = analog.wfm_rcv(
        	quad_rate=quad_rate,
        	audio_decimation=10,
        )
        self.analog_quadrature_demod_cf_0 = analog.quadrature_demod_cf((quad_rate/(2*math.pi*75e3)))
        self.analog_fm_demod_cf_0 = analog.fm_demod_cf(
        	channel_rate=quad_rate,
        	audio_decim=10,
        	deviation=75e3,
        	audio_pass=15e3,
        	audio_stop=16e3,
        	gain=1,
        	tau=(50e-6),
        )


        ##################################################
        # Connections
        ##################################################
        self.connect((self.analog_fm_demod_cf_0, 0), (self.blocks_file_sink_fm50, 0))
        self.connect((self.analog_quadrature_demod_cf_0, 0), (self.blocks_file_sink_mpx, 0))
        self.connect((self.analog_wfm_rcv_0, 0), (self.blocks_file_sink_wbfm75, 0))
        self.connect((self.blocks_file_source_0, 0), (self.blocks_interleaved_char_to_complex_0, 0))
        self.connect((self.blocks_interleaved_char_to_complex_0, 0), (self.freq_xlating_fir_filter_xxx_0, 0))
        self.connect((self.freq_xlating_fir_filter_xxx_0, 0), (self.analog_fm_demod_cf_0, 0))
        self.connect((self.freq_xlating_fir_filter_xxx_0, 0), (self.analog_quadrature_demod_cf_0, 0))
        self.connect((self.freq_xlating_fir_filter_xxx_0, 0), (self.analog_wfm_rcv_0, 0))


    def get_samp_rate(self):
        return self.samp_rate

    def set_samp_rate(self, samp_rate):
        self.samp_rate = samp_rate
        self.freq_xlating_fir_filter_xxx_0.set_taps(firdes.low_pass(1, self.samp_rate, 120e3, 20e3))

    def get_recording(self):
        return self.recording

    def set_recording(self, recording):
        self.recording = recording
        self.blocks_file_sink_fm50.open(self.folder + "/gnuradio/" + self.recording + "_gr_fm50.f32")
        self.blocks_file_sink_mpx.open(self.folder + "/gnuradio/" + self.recording + "_gr_mpx.f32")
        self.blocks_file_sink_wbfm75.open(self.folder + "/gnuradio/" + self.recording + "_gr_wbfm75.f32")

    def get_quad_rate(self):
        return self.quad_rate

    def set_quad_rate(self, quad_rate):
        self.quad_rate = quad_rate
        self.analog_quadrature_demod_cf_0.set_gain((self.quad_rate/(2*math.pi*75e3)))

    def get_folder(self):
        return self.folder

    def set_folder(self, folder):
        self.folder = folder
        self.blocks_file_sink_fm50.open(self.folder + "/gnuradio/" + self.recording + "_gr_fm50.f32")
        self.blocks_file_sink_mpx.open(self.folder + "/gnuradio/" + self.recording + "_gr_mpx.f32")
        self.blocks_file_sink_wbfm75.open(self.folder + "/gnuradio/" + self.recording + "_gr_wbfm75.f32")




def main(top_block_cls=wbfm_reference_grc, options=None):
    tb = top_block_cls()

    def sig_handler(sig=None, frame=None):
        tb.stop()
        tb.wait()

        sys.exit(0)

    signal.signal(signal.SIGINT, sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    tb.start()
    tb.flowgraph_started.set()

    tb.wait()


if __name__ == '__main__':
    main()
