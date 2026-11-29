#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#
# SPDX-License-Identifier: GPL-3.0
#
# GNU Radio Python Flow Graph
# Title: Radio ML
# GNU Radio version: 3.10.7.0

from gnuradio import blocks
import numpy
from gnuradio import channels
from gnuradio.filter import firdes
from gnuradio import digital
from gnuradio import gr
from gnuradio.fft import window
import sys
import signal
from argparse import ArgumentParser
from gnuradio.eng_arg import eng_float, intx
from gnuradio import eng_notation
from src.generator import constellation


def snipfcn_snippet_0(self):
    numpy.random.seed(self.seed)


def snippets_init_before_blocks(tb):
    snipfcn_snippet_0(tb)


class radioml_tx(gr.top_block):

    def __init__(self, esn0_db=0, mod='QPSK', n_muestras=100000, seed=0):
        gr.top_block.__init__(self, "Radio ML", catch_exceptions=True)

        ##################################################
        # Parameters
        ##################################################
        self.esn0_db = esn0_db
        self.mod = mod
        self.n_muestras = n_muestras
        self.seed = seed

        ##################################################
        # Variables
        ##################################################
        self.variable_constellation_0 = variable_constellation_0 = digital.constellation_calcdist(list(constellation(mod)), list(range(len(constellation(mod)))),
        4, 1, digital.constellation.POWER_NORMALIZATION).base()
        self.samp_rate = samp_rate = 32000

        ##################################################
        # Blocks
        ##################################################
        snippets_init_before_blocks(self)
        self.digital_constellation_modulator_0 = digital.generic_mod(
            constellation=variable_constellation_0,
            differential=False,
            samples_per_symbol=8,
            pre_diff_code=True,
            excess_bw=0.35,
            verbose=False,
            log=False,
            truncate=False)
        self.channels_channel_model_0 = channels.channel_model(
            noise_voltage=1,
            frequency_offset=0.0,
            epsilon=1.0,
            taps=[1.0],
            noise_seed=seed,
            block_tags=False)
        self.blocks_multiply_const_vxx_0 = blocks.multiply_const_cc((10**(esn0_db/10)/8)**0.5)
        self.blocks_head_0 = blocks.head(gr.sizeof_gr_complex*1, n_muestras)
        self.blocks_file_sink_0 = blocks.file_sink(gr.sizeof_gr_complex*1, '/home/lcmj2803/coms_proyecto2/data/gnuradio/tx.cfile', False)
        self.blocks_file_sink_0.set_unbuffered(False)
        self.analog_random_source_x_0 = blocks.vector_source_b(list(map(int, numpy.random.randint(0, 256, 20000))), True)


        ##################################################
        # Connections
        ##################################################
        self.connect((self.analog_random_source_x_0, 0), (self.digital_constellation_modulator_0, 0))
        self.connect((self.blocks_head_0, 0), (self.blocks_file_sink_0, 0))
        self.connect((self.blocks_multiply_const_vxx_0, 0), (self.channels_channel_model_0, 0))
        self.connect((self.channels_channel_model_0, 0), (self.blocks_head_0, 0))
        self.connect((self.digital_constellation_modulator_0, 0), (self.blocks_multiply_const_vxx_0, 0))


    def get_esn0_db(self):
        return self.esn0_db

    def set_esn0_db(self, esn0_db):
        self.esn0_db = esn0_db
        self.blocks_multiply_const_vxx_0.set_k((10**(self.esn0_db/10)/8)**0.5)

    def get_mod(self):
        return self.mod

    def set_mod(self, mod):
        self.mod = mod

    def get_n_muestras(self):
        return self.n_muestras

    def set_n_muestras(self, n_muestras):
        self.n_muestras = n_muestras
        self.blocks_head_0.set_length(self.n_muestras)

    def get_seed(self):
        return self.seed

    def set_seed(self, seed):
        self.seed = seed

    def get_variable_constellation_0(self):
        return self.variable_constellation_0

    def set_variable_constellation_0(self, variable_constellation_0):
        self.variable_constellation_0 = variable_constellation_0

    def get_samp_rate(self):
        return self.samp_rate

    def set_samp_rate(self, samp_rate):
        self.samp_rate = samp_rate
        self.blocks_throttle2_0.set_sample_rate(self.samp_rate)



def argument_parser():
    parser = ArgumentParser()
    parser.add_argument(
        "--esn0-db", dest="esn0_db", type=eng_float, default=eng_notation.num_to_str(float(0)),
        help="Set esn0_db [default=%(default)r]")
    parser.add_argument(
        "--mod", dest="mod", type=str, default='QPSK',
        help="Set mod [default=%(default)r]")
    parser.add_argument(
        "--n-muestras", dest="n_muestras", type=intx, default=100000,
        help="Set n_muestras [default=%(default)r]")
    parser.add_argument(
        "--seed", dest="seed", type=intx, default=0,
        help="Set seed [default=%(default)r]")
    return parser


def main(top_block_cls=radioml_tx, options=None):
    if options is None:
        options = argument_parser().parse_args()
    tb = top_block_cls(esn0_db=options.esn0_db, mod=options.mod, n_muestras=options.n_muestras, seed=options.seed)

    def sig_handler(sig=None, frame=None):
        tb.stop()
        tb.wait()

        sys.exit(0)

    signal.signal(signal.SIGINT, sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    tb.start()

    tb.wait()


if __name__ == '__main__':
    main()
