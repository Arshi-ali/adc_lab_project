#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#
# SPDX-License-Identifier: GPL-3.0
#
# GNU Radio Python Flow Graph
# Title: Lab 12 views: HackRF recording through GNU Radio
# Author: Tehniyat & Arshi
# Description: Lab 12 views of a HackRF recording: offset tuning, clipping check, noise floor, time-domain signals
# GNU Radio version: 3.10.12.0

from PyQt5 import Qt
from gnuradio import qtgui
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
from PyQt5 import Qt
from argparse import ArgumentParser
from gnuradio.eng_arg import eng_float, intx
from gnuradio import eng_notation
import sip
import threading



class lab12_views(gr.top_block, Qt.QWidget):

    def __init__(self):
        gr.top_block.__init__(self, "Lab 12 views: HackRF recording through GNU Radio", catch_exceptions=True)
        Qt.QWidget.__init__(self)
        self.setWindowTitle("Lab 12 views: HackRF recording through GNU Radio")
        qtgui.util.check_set_qss()
        try:
            self.setWindowIcon(Qt.QIcon.fromTheme('gnuradio-grc'))
        except BaseException as exc:
            print(f"Qt GUI: Could not set Icon: {str(exc)}", file=sys.stderr)
        self.top_scroll_layout = Qt.QVBoxLayout()
        self.setLayout(self.top_scroll_layout)
        self.top_scroll = Qt.QScrollArea()
        self.top_scroll.setFrameStyle(Qt.QFrame.NoFrame)
        self.top_scroll_layout.addWidget(self.top_scroll)
        self.top_scroll.setWidgetResizable(True)
        self.top_widget = Qt.QWidget()
        self.top_scroll.setWidget(self.top_widget)
        self.top_layout = Qt.QVBoxLayout(self.top_widget)
        self.top_grid_layout = Qt.QGridLayout()
        self.top_layout.addLayout(self.top_grid_layout)

        self.settings = Qt.QSettings("gnuradio/flowgraphs", "lab12_views")

        try:
            geometry = self.settings.value("geometry")
            if geometry:
                self.restoreGeometry(geometry)
        except BaseException as exc:
            print(f"Qt GUI: Could not restore geometry: {str(exc)}", file=sys.stderr)
        self.flowgraph_started = threading.Event()

        ##################################################
        # Variables
        ##################################################
        self.samp_rate = samp_rate = 2e6
        self.recording = recording = "live_106.2MHz_130215"
        self.quad_rate = quad_rate = 500e3
        self.offset = offset = 250e3
        self.folder = folder = "/Users/tehniatayub/Desktop/radio_detective/outputs"

        ##################################################
        # Blocks
        ##################################################

        self.qtgui_time_sink_iq = qtgui.time_sink_c(
            2000, #size
            samp_rate, #samp_rate
            "1. Raw I/Q over time (clipping check: should stay well inside +-1)", #name
            1, #number of inputs
            None # parent
        )
        self.qtgui_time_sink_iq.set_update_time(0.10)
        self.qtgui_time_sink_iq.set_y_axis(-1.1, 1.1)

        self.qtgui_time_sink_iq.set_y_label('Amplitude (full scale = 1)', "")

        self.qtgui_time_sink_iq.enable_tags(False)
        self.qtgui_time_sink_iq.set_trigger_mode(qtgui.TRIG_MODE_FREE, qtgui.TRIG_SLOPE_POS, 0.0, 0, 0, "")
        self.qtgui_time_sink_iq.enable_autoscale(False)
        self.qtgui_time_sink_iq.enable_grid(True)
        self.qtgui_time_sink_iq.enable_axis_labels(True)
        self.qtgui_time_sink_iq.enable_control_panel(False)
        self.qtgui_time_sink_iq.enable_stem_plot(False)


        labels = ['I', 'Q', 'Signal 3', 'Signal 4', 'Signal 5',
            'Signal 6', 'Signal 7', 'Signal 8', 'Signal 9', 'Signal 10']
        widths = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        colors = ['blue', 'red', 'green', 'black', 'cyan',
            'magenta', 'yellow', 'dark red', 'dark green', 'dark blue']
        alphas = [1.0, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0]
        styles = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        markers = [-1, -1, -1, -1, -1,
            -1, -1, -1, -1, -1]


        for i in range(2):
            if len(labels[i]) == 0:
                if (i % 2 == 0):
                    self.qtgui_time_sink_iq.set_line_label(i, "Re{{Data {0}}}".format(i/2))
                else:
                    self.qtgui_time_sink_iq.set_line_label(i, "Im{{Data {0}}}".format(i/2))
            else:
                self.qtgui_time_sink_iq.set_line_label(i, labels[i])
            self.qtgui_time_sink_iq.set_line_width(i, widths[i])
            self.qtgui_time_sink_iq.set_line_color(i, colors[i])
            self.qtgui_time_sink_iq.set_line_style(i, styles[i])
            self.qtgui_time_sink_iq.set_line_marker(i, markers[i])
            self.qtgui_time_sink_iq.set_line_alpha(i, alphas[i])

        self._qtgui_time_sink_iq_win = sip.wrapinstance(self.qtgui_time_sink_iq.qwidget(), Qt.QWidget)
        self.top_grid_layout.addWidget(self._qtgui_time_sink_iq_win, 0, 0, 1, 1)
        for r in range(0, 1):
            self.top_grid_layout.setRowStretch(r, 1)
        for c in range(0, 1):
            self.top_grid_layout.setColumnStretch(c, 1)
        self.qtgui_time_sink_audio = qtgui.time_sink_f(
            25000, #size
            quad_rate/10, #samp_rate
            "6. Demodulated audio over time (0.5 s)", #name
            1, #number of inputs
            None # parent
        )
        self.qtgui_time_sink_audio.set_update_time(0.10)
        self.qtgui_time_sink_audio.set_y_axis(-1, 1)

        self.qtgui_time_sink_audio.set_y_label('Audio', "")

        self.qtgui_time_sink_audio.enable_tags(False)
        self.qtgui_time_sink_audio.set_trigger_mode(qtgui.TRIG_MODE_FREE, qtgui.TRIG_SLOPE_POS, 0.0, 0, 0, "")
        self.qtgui_time_sink_audio.enable_autoscale(True)
        self.qtgui_time_sink_audio.enable_grid(True)
        self.qtgui_time_sink_audio.enable_axis_labels(True)
        self.qtgui_time_sink_audio.enable_control_panel(False)
        self.qtgui_time_sink_audio.enable_stem_plot(False)

        self.qtgui_time_sink_audio.disable_legend()

        labels = ['audio', 'Signal 2', 'Signal 3', 'Signal 4', 'Signal 5',
            'Signal 6', 'Signal 7', 'Signal 8', 'Signal 9', 'Signal 10']
        widths = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        colors = ['blue', 'red', 'green', 'black', 'cyan',
            'magenta', 'yellow', 'dark red', 'dark green', 'dark blue']
        alphas = [1.0, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0]
        styles = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        markers = [-1, -1, -1, -1, -1,
            -1, -1, -1, -1, -1]


        for i in range(1):
            if len(labels[i]) == 0:
                self.qtgui_time_sink_audio.set_line_label(i, "Data {0}".format(i))
            else:
                self.qtgui_time_sink_audio.set_line_label(i, labels[i])
            self.qtgui_time_sink_audio.set_line_width(i, widths[i])
            self.qtgui_time_sink_audio.set_line_color(i, colors[i])
            self.qtgui_time_sink_audio.set_line_style(i, styles[i])
            self.qtgui_time_sink_audio.set_line_marker(i, markers[i])
            self.qtgui_time_sink_audio.set_line_alpha(i, alphas[i])

        self._qtgui_time_sink_audio_win = sip.wrapinstance(self.qtgui_time_sink_audio.qwidget(), Qt.QWidget)
        self.top_grid_layout.addWidget(self._qtgui_time_sink_audio_win, 2, 1, 1, 1)
        for r in range(2, 3):
            self.top_grid_layout.setRowStretch(r, 1)
        for c in range(1, 2):
            self.top_grid_layout.setColumnStretch(c, 1)
        self.qtgui_histogram_sink_mag = qtgui.histogram_sink_f(
            20000,
            100,
            0,
            1.5,
            "2. How loud the samples are (gain check: no pile-up near 1)",
            1,
            None # parent
        )

        self.qtgui_histogram_sink_mag.set_update_time(0.20)
        self.qtgui_histogram_sink_mag.enable_autoscale(True)
        self.qtgui_histogram_sink_mag.enable_accumulate(False)
        self.qtgui_histogram_sink_mag.enable_grid(True)
        self.qtgui_histogram_sink_mag.enable_axis_labels(True)

        self.qtgui_histogram_sink_mag.disable_legend()

        labels = ['|x|', '', '', '', '',
            '', '', '', '', '']
        widths = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        colors = ["blue", "red", "green", "black", "cyan",
            "magenta", "yellow", "dark red", "dark green", "dark blue"]
        styles = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        markers= [-1, -1, -1, -1, -1,
            -1, -1, -1, -1, -1]
        alphas = [1.0, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0]

        for i in range(1):
            if len(labels[i]) == 0:
                self.qtgui_histogram_sink_mag.set_line_label(i, "Data {0}".format(i))
            else:
                self.qtgui_histogram_sink_mag.set_line_label(i, labels[i])
            self.qtgui_histogram_sink_mag.set_line_width(i, widths[i])
            self.qtgui_histogram_sink_mag.set_line_color(i, colors[i])
            self.qtgui_histogram_sink_mag.set_line_style(i, styles[i])
            self.qtgui_histogram_sink_mag.set_line_marker(i, markers[i])
            self.qtgui_histogram_sink_mag.set_line_alpha(i, alphas[i])

        self._qtgui_histogram_sink_mag_win = sip.wrapinstance(self.qtgui_histogram_sink_mag.qwidget(), Qt.QWidget)
        self.top_grid_layout.addWidget(self._qtgui_histogram_sink_mag_win, 0, 1, 1, 1)
        for r in range(0, 1):
            self.top_grid_layout.setRowStretch(r, 1)
        for c in range(1, 2):
            self.top_grid_layout.setColumnStretch(c, 1)
        self.qtgui_freq_sink_raw = qtgui.freq_sink_c(
            4096, #size
            window.WIN_BLACKMAN_hARRIS, #wintype
            0, #fc
            samp_rate, #bw
            "3. Spectrum of the recording (offset tuning: station at +250 kHz; noise floor)", #name
            1,
            None # parent
        )
        self.qtgui_freq_sink_raw.set_update_time(0.10)
        self.qtgui_freq_sink_raw.set_y_axis((-110), (-10))
        self.qtgui_freq_sink_raw.set_y_label('Relative Gain', 'dB')
        self.qtgui_freq_sink_raw.set_trigger_mode(qtgui.TRIG_MODE_FREE, 0.0, 0, "")
        self.qtgui_freq_sink_raw.enable_autoscale(False)
        self.qtgui_freq_sink_raw.enable_grid(True)
        self.qtgui_freq_sink_raw.set_fft_average(0.1)
        self.qtgui_freq_sink_raw.enable_axis_labels(True)
        self.qtgui_freq_sink_raw.enable_control_panel(False)
        self.qtgui_freq_sink_raw.set_fft_window_normalized(False)

        self.qtgui_freq_sink_raw.disable_legend()


        labels = [recording, '', '', '', '',
            '', '', '', '', '']
        widths = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        colors = ["blue", "red", "green", "black", "cyan",
            "magenta", "yellow", "dark red", "dark green", "dark blue"]
        alphas = [1.0, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0]

        for i in range(1):
            if len(labels[i]) == 0:
                self.qtgui_freq_sink_raw.set_line_label(i, "Data {0}".format(i))
            else:
                self.qtgui_freq_sink_raw.set_line_label(i, labels[i])
            self.qtgui_freq_sink_raw.set_line_width(i, widths[i])
            self.qtgui_freq_sink_raw.set_line_color(i, colors[i])
            self.qtgui_freq_sink_raw.set_line_alpha(i, alphas[i])

        self._qtgui_freq_sink_raw_win = sip.wrapinstance(self.qtgui_freq_sink_raw.qwidget(), Qt.QWidget)
        self.top_grid_layout.addWidget(self._qtgui_freq_sink_raw_win, 1, 0, 1, 1)
        for r in range(1, 2):
            self.top_grid_layout.setRowStretch(r, 1)
        for c in range(0, 1):
            self.top_grid_layout.setColumnStretch(c, 1)
        self.qtgui_freq_sink_mpx = qtgui.freq_sink_f(
            4096, #size
            window.WIN_BLACKMAN_hARRIS, #wintype
            0, #fc
            quad_rate, #bw
            "5. MPX spectrum (19 kHz pilot, stereo band, RDS at 57 kHz)", #name
            1,
            None # parent
        )
        self.qtgui_freq_sink_mpx.set_update_time(0.10)
        self.qtgui_freq_sink_mpx.set_y_axis((-100), 0)
        self.qtgui_freq_sink_mpx.set_y_label('Relative Gain', 'dB')
        self.qtgui_freq_sink_mpx.set_trigger_mode(qtgui.TRIG_MODE_FREE, 0.0, 0, "")
        self.qtgui_freq_sink_mpx.enable_autoscale(False)
        self.qtgui_freq_sink_mpx.enable_grid(True)
        self.qtgui_freq_sink_mpx.set_fft_average(0.1)
        self.qtgui_freq_sink_mpx.enable_axis_labels(True)
        self.qtgui_freq_sink_mpx.enable_control_panel(False)
        self.qtgui_freq_sink_mpx.set_fft_window_normalized(False)

        self.qtgui_freq_sink_mpx.disable_legend()

        self.qtgui_freq_sink_mpx.set_plot_pos_half(not False)

        labels = ['MPX', '', '', '', '',
            '', '', '', '', '']
        widths = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        colors = ["blue", "red", "green", "black", "cyan",
            "magenta", "yellow", "dark red", "dark green", "dark blue"]
        alphas = [1.0, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0]

        for i in range(1):
            if len(labels[i]) == 0:
                self.qtgui_freq_sink_mpx.set_line_label(i, "Data {0}".format(i))
            else:
                self.qtgui_freq_sink_mpx.set_line_label(i, labels[i])
            self.qtgui_freq_sink_mpx.set_line_width(i, widths[i])
            self.qtgui_freq_sink_mpx.set_line_color(i, colors[i])
            self.qtgui_freq_sink_mpx.set_line_alpha(i, alphas[i])

        self._qtgui_freq_sink_mpx_win = sip.wrapinstance(self.qtgui_freq_sink_mpx.qwidget(), Qt.QWidget)
        self.top_grid_layout.addWidget(self._qtgui_freq_sink_mpx_win, 2, 0, 1, 1)
        for r in range(2, 3):
            self.top_grid_layout.setRowStretch(r, 1)
        for c in range(0, 1):
            self.top_grid_layout.setColumnStretch(c, 1)
        self.qtgui_freq_sink_bb = qtgui.freq_sink_c(
            2048, #size
            window.WIN_BLACKMAN_hARRIS, #wintype
            0, #fc
            quad_rate, #bw
            "4. After offset tuning and the channel filter (station centred at 0 Hz)", #name
            1,
            None # parent
        )
        self.qtgui_freq_sink_bb.set_update_time(0.10)
        self.qtgui_freq_sink_bb.set_y_axis((-110), (-10))
        self.qtgui_freq_sink_bb.set_y_label('Relative Gain', 'dB')
        self.qtgui_freq_sink_bb.set_trigger_mode(qtgui.TRIG_MODE_FREE, 0.0, 0, "")
        self.qtgui_freq_sink_bb.enable_autoscale(False)
        self.qtgui_freq_sink_bb.enable_grid(True)
        self.qtgui_freq_sink_bb.set_fft_average(0.1)
        self.qtgui_freq_sink_bb.enable_axis_labels(True)
        self.qtgui_freq_sink_bb.enable_control_panel(False)
        self.qtgui_freq_sink_bb.set_fft_window_normalized(False)

        self.qtgui_freq_sink_bb.disable_legend()


        labels = ['baseband', '', '', '', '',
            '', '', '', '', '']
        widths = [1, 1, 1, 1, 1,
            1, 1, 1, 1, 1]
        colors = ["blue", "red", "green", "black", "cyan",
            "magenta", "yellow", "dark red", "dark green", "dark blue"]
        alphas = [1.0, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0]

        for i in range(1):
            if len(labels[i]) == 0:
                self.qtgui_freq_sink_bb.set_line_label(i, "Data {0}".format(i))
            else:
                self.qtgui_freq_sink_bb.set_line_label(i, labels[i])
            self.qtgui_freq_sink_bb.set_line_width(i, widths[i])
            self.qtgui_freq_sink_bb.set_line_color(i, colors[i])
            self.qtgui_freq_sink_bb.set_line_alpha(i, alphas[i])

        self._qtgui_freq_sink_bb_win = sip.wrapinstance(self.qtgui_freq_sink_bb.qwidget(), Qt.QWidget)
        self.top_grid_layout.addWidget(self._qtgui_freq_sink_bb_win, 1, 1, 1, 1)
        for r in range(1, 2):
            self.top_grid_layout.setRowStretch(r, 1)
        for c in range(1, 2):
            self.top_grid_layout.setColumnStretch(c, 1)
        self.freq_xlating_fir_filter_xxx_0 = filter.freq_xlating_fir_filter_ccf(4, firdes.low_pass(1, samp_rate, 120e3, 20e3), offset, samp_rate)
        self.blocks_throttle_0 = blocks.throttle(gr.sizeof_gr_complex*1, samp_rate,True)
        self.blocks_interleaved_char_to_complex_0 = blocks.interleaved_char_to_complex(False,128)
        self.blocks_file_source_0 = blocks.file_source(gr.sizeof_char*1, '/Users/tehniatayub/Desktop/radio_detective/outputs/live/live_106.2MHz_124127.bin', True, 0, 0)
        self.blocks_file_source_0.set_begin_tag(pmt.PMT_NIL)
        self.blocks_complex_to_mag_0 = blocks.complex_to_mag(1)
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
        self.connect((self.analog_fm_demod_cf_0, 0), (self.qtgui_time_sink_audio, 0))
        self.connect((self.analog_quadrature_demod_cf_0, 0), (self.qtgui_freq_sink_mpx, 0))
        self.connect((self.blocks_complex_to_mag_0, 0), (self.qtgui_histogram_sink_mag, 0))
        self.connect((self.blocks_file_source_0, 0), (self.blocks_interleaved_char_to_complex_0, 0))
        self.connect((self.blocks_interleaved_char_to_complex_0, 0), (self.blocks_throttle_0, 0))
        self.connect((self.blocks_throttle_0, 0), (self.blocks_complex_to_mag_0, 0))
        self.connect((self.blocks_throttle_0, 0), (self.freq_xlating_fir_filter_xxx_0, 0))
        self.connect((self.blocks_throttle_0, 0), (self.qtgui_freq_sink_raw, 0))
        self.connect((self.blocks_throttle_0, 0), (self.qtgui_time_sink_iq, 0))
        self.connect((self.freq_xlating_fir_filter_xxx_0, 0), (self.analog_fm_demod_cf_0, 0))
        self.connect((self.freq_xlating_fir_filter_xxx_0, 0), (self.analog_quadrature_demod_cf_0, 0))
        self.connect((self.freq_xlating_fir_filter_xxx_0, 0), (self.qtgui_freq_sink_bb, 0))


    def closeEvent(self, event):
        self.settings = Qt.QSettings("gnuradio/flowgraphs", "lab12_views")
        self.settings.setValue("geometry", self.saveGeometry())
        self.stop()
        self.wait()

        event.accept()

    def get_samp_rate(self):
        return self.samp_rate

    def set_samp_rate(self, samp_rate):
        self.samp_rate = samp_rate
        self.blocks_throttle_0.set_sample_rate(self.samp_rate)
        self.freq_xlating_fir_filter_xxx_0.set_taps(firdes.low_pass(1, self.samp_rate, 120e3, 20e3))
        self.qtgui_freq_sink_raw.set_frequency_range(0, self.samp_rate)
        self.qtgui_time_sink_iq.set_samp_rate(self.samp_rate)

    def get_recording(self):
        return self.recording

    def set_recording(self, recording):
        self.recording = recording

    def get_quad_rate(self):
        return self.quad_rate

    def set_quad_rate(self, quad_rate):
        self.quad_rate = quad_rate
        self.analog_quadrature_demod_cf_0.set_gain((self.quad_rate/(2*math.pi*75e3)))
        self.qtgui_freq_sink_bb.set_frequency_range(0, self.quad_rate)
        self.qtgui_freq_sink_mpx.set_frequency_range(0, self.quad_rate)
        self.qtgui_time_sink_audio.set_samp_rate(self.quad_rate/10)

    def get_offset(self):
        return self.offset

    def set_offset(self, offset):
        self.offset = offset
        self.freq_xlating_fir_filter_xxx_0.set_center_freq(self.offset)

    def get_folder(self):
        return self.folder

    def set_folder(self, folder):
        self.folder = folder




def main(top_block_cls=lab12_views, options=None):

    qapp = Qt.QApplication(sys.argv)

    tb = top_block_cls()

    tb.start()
    tb.flowgraph_started.set()

    tb.show()

    def sig_handler(sig=None, frame=None):
        tb.stop()
        tb.wait()

        Qt.QApplication.quit()

    signal.signal(signal.SIGINT, sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    timer = Qt.QTimer()
    timer.start(500)
    timer.timeout.connect(lambda: None)

    qapp.exec_()

if __name__ == '__main__':
    main()
