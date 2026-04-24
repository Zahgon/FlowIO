import array
import copy
from operator import and_
from pathlib import Path
from struct import calcsize, iter_unpack
from warnings import warn
import os
import re
import numpy as np
from functools import reduce
from .create_fcs import create_fcs
from .exceptions import FCSParsingError, DataOffsetDiscrepancyError, MultipleDataSetsError

try:
    # noinspection PyUnresolvedReferences, PyUnboundLocalVariable
    basestring
except NameError:
    # noinspection PyShadowingBuiltins
    basestring = str


def _next_power_of_2(x):
    pass


class FlowData(object):
    """
    Object representing a Flow Cytometry Standard (FCS) file.
    FCS versions 2.0, 3.0, and 3.1 are supported.

    Note on ignore_offset_error:
        Some FCS files incorrectly report the location of the last data byte
        as the last byte exclusive of the data section rather than the last
        byte inclusive of the data section. Technically, these are invalid
        FCS files but these are not corrupted data files. To attempt to read
        in these files, set the `ignore_offset_error` option to True.

    Note on ignore_offset_discrepancy and use_header_offset:
        The byte offset location for the DATA segment is defined in 2 places
        in an FCS file: the HEADER and the TEXT segments. By default, FlowIO
        uses the offset values found in the TEXT segment. If the HEADER values
        differ from the TEXT values, a DataOffsetDiscrepancyError will be
        raised. This option allows overriding this error to force the loading
        of the FCS file. The related `use_header_offset` can be used to
        force loading the file using the data offset locations found in the
        HEADER section rather than the TEXT section. Setting `use_header_offset`
        to True is equivalent to setting both options to True, meaning no
        error will be raised for an offset discrepancy.

    :ivar analysis: dictionary of key/value pairs from the ANALYSIS section (if present)
    :ivar channel_count: number of channels of event data
    :ivar channels: a dictionary of channel information, with key as channel number
        and value as a dictionary with 'pne', 'png', 'pnn', 'pnr', and 'pns' metadata
    :ivar data_type: type of data in DATA segment (ASCII, integer, floating point)
    :ivar event_count: number of events
    :ivar events: 1-D array of unprocessed event data
    :ivar file_size: file size of the imported FCS file
    :ivar fluoro_indices: list of indices of fluorescent channels
    :ivar header: dictionary of key/value pairs from the HEADER section
    :ivar name: file name of the imported FCS file
    :ivar null_channels: list of channel indices not intended for analysis
    :ivar pnn_labels: list of names for parameters (required)
    :ivar pnr_values: list of channel range values (required)
    :ivar pns_labels: list of optional names for parameters
    :ivar scatter_indices: list of indices of scatter channels
    :ivar text: dictionary of key/value pairs from the TEXT section
    :ivar time_index: index of the time channel
    :ivar version: FCS version of the imported file

    :param fcs_file: a file path string, Path instance, or file handle to an FCS file
    :param ignore_offset_error: option to ignore data offset error (see above note), default is False
    :param ignore_offset_discrepancy: option to ignore discrepancy between the HEADER
        and TEXT values for the DATA byte offset location, default is False
    :param use_header_offsets: use the HEADER section for the data offset locations, default is False.
        Setting this option to True also suppresses an error in cases of an offset discrepancy.
    :param only_text: option to only read the TEXT segment of the FCS file without loading event data,
        default is False
    :param nextdata_offset: an integer indicating the byte offset for a data set, used for reading
        a data set from FCS file contain multiple data sets
    :param null_channel_list: list of PnN labels corresponding to null channels. Null channels are
        omitted from fluoro_indices, scatter_indices, and time_index.
    """
    def __init__(
            self,
            fcs_file,
            ignore_offset_error=False,
            ignore_offset_discrepancy=False,
            use_header_offsets=False,
            only_text=False,
            nextdata_offset=None,
            null_channel_list=None
    ):
        # Determine input type and its name.
        # Some file handles may not have a file name, they
        # are "in memory" files.
        self.name = None
        if isinstance(fcs_file, str):
            # Received a string for the file path, and the name
            # attribute from the resulting file handle is a full
            # path, so strip out just the file name
            self._fh = open(str(fcs_file), 'rb')
            self.name = os.path.basename(self._fh.name)
        elif isinstance(fcs_file, Path):
            # Received a Path object. These are guaranteed to
            # have a 'name' attribute and that is the base name.
            self._fh = open(str(fcs_file), 'rb')
            self.name = fcs_file.name
        else:
            # Not a string or Path object, may be an object
            # from the 'io' module. If so, not all have a 'name'
            # attribute (e.g. StringIO), so may be in memory.
            self._fh = fcs_file

            if hasattr(fcs_file, 'name'):
                self.name = fcs_file.name
            else:
                self.name = "InMemoryFile"

        current_offset = nextdata_offset if nextdata_offset else 0

        self._ignore_offset = ignore_offset_error

        # Get actual file size for sanity check of data section
        self._fh.seek(0, os.SEEK_END)
        self.file_size = self._fh.tell()
        self._fh.seek(current_offset)  # reset to beginning before parsing

        # parse headers
        self.header = self.__parse_header(current_offset)

        # Get FCS version from the header for convenient lookup
        self.version = self.header['version']

        # parse text
        self.text = self.__parse_text(
            current_offset,
            self.header['text_start'],
            self.header['text_stop']
        )

        if int(self.text.get("nextdata", "0")) != 0 and nextdata_offset is None:
            self._fh.close()
            raise MultipleDataSetsError(
                "%s contains multiple data sets, use read_multiple_data_sets function" % self.name
            )

        self.channel_count = int(self.text['par'])
        self.event_count = int(self.text['tot'])
        self.data_type = self.text['datatype']

        # parse analysis
        try:
            # noinspection SpellCheckingInspection
            a_start = int(self.text['beginanalysis'])
        except KeyError:
            a_start = self.header['analysis_start']
        try:
            # noinspection SpellCheckingInspection
            a_stop = int(self.text['endanalysis'])
        except KeyError:
            a_stop = self.header['analysis_stop']

        self.analysis = self.__parse_analysis(current_offset, a_start, a_stop)

        # parse data
        # Note: For FCS 3.0 & 3.1 files, byte offset locations can be found in both
        #    the HEADER & TEXT segments. FCS 2.0 files only specify the HEADER for
        #    storing offset locations, however these files will sometimes contain
        #    TEXT keywords for the locations as well.
        #
        #    For 2.0 files we will check only the HEADER for the values.
        #    For 3.0 & 3.1 We will check both & ensure they agree. If a discrepancy
        #    is found, raise a DataOffsetDiscrepancyError. This behaviour can be
        #    overridden by setting the ignore_offset_discrepancy option to True.
        #    Users can force the use of the HEADER values for the data lookup by
        #    setting the use_header_offsets option to True.
        header_data_start = self.header['data_start']
        header_data_stop = self.header['data_stop']

        if self.version == '2.0':
            # FCS 2.0 didn't have offset keywords in TEXT.
            # Also, if the user specifies we'll use the HEADER.
            data_start = header_data_start
            data_stop = header_data_stop
        else:
            # For 3.0, 3.1, or some other value check if user specified
            # offsets, else use the TEXT section (but we'll check for
            # discrepancy)
            if use_header_offsets:
                # this option bypasses discrepancy checking between HEADER & TEXT values
                data_start = header_data_start
                data_stop = header_data_stop
            else:
                # use TEXT section
                # noinspection SpellCheckingInspection
                data_start = int(self.text['begindata'])
                # noinspection SpellCheckingInspection
                data_stop = int(self.text['enddata'])

                # check if different from HEADER values & not due to large file
                if data_start != header_data_start:
                    # may be due to large file (>99,999,999) where HEADER values will be 0
                    # The FCS 3.1 spec states:
                    #   When any portion of a segment falls outside the 99,999,999 byte
                    #   limit, '0's are substituted in the HEADER for that segments begin
                    #   and end byte offset.
                    # So we need to check the TEXT value for the DATA end location, since
                    # the limit may not be reached at the start location. If the DATA end
                    # offset is above the limit, BOTH the HEADER values should be 0.
                    if header_data_start == 0 and data_stop > 99_999_999:
                        # this is OK, it's just a large file
                        pass
                    elif ignore_offset_discrepancy:
                        # user has specified to ignore the discrepancy
                        pass
                    else:
                        self._fh.close()
                        raise DataOffsetDiscrepancyError(
                            "%s has a discrepancy in the DATA start byte location: %d (HEADER) vs %d (TEXT)"
                            % (self.name, header_data_start, data_start)
                        )

                # same logic for DATA stop location
                if data_stop != header_data_stop:
                    if header_data_stop == 0 and data_stop > 99_999_999:
                        # this is OK, it's just a large file
                        pass
                    elif ignore_offset_discrepancy:
                        # user has specified to ignore the discrepancy
                        pass
                    else:
                        self._fh.close()
                        raise DataOffsetDiscrepancyError(
                            "%s has a discrepancy in the DATA end byte location: %d (HEADER) vs %d (TEXT)"
                            % (self.name, header_data_stop, data_stop)
                        )

        if data_stop > self.file_size:
            self._fh.close()
            raise FCSParsingError("FCS file indicates data section greater than file size")

        # Extract channel metadata from the text data.
        # Need this for pre-processing the event data.
        self.channels = self.__extract_channel_metadata()

        # Setup variables we'll need for storing various channel related metadata
        self.pnn_labels = list()
        self.pns_labels = list()
        self.pnr_values = list()
        self.fluoro_indices = list()
        self.scatter_indices = list()
        self.time_index = None

        # Ensure null channels is a list for checking later
        if null_channel_list is None:
            self.null_channels = []
        else:
            self.null_channels = null_channel_list

        for n in sorted([int(k) for k in self.channels.keys()]):
            channel_dict = self.channels[n]

            channel_label = channel_dict['pnn']
            self.pnn_labels.append(channel_label)
            self.pns_labels.append(channel_dict['pns'])
            self.pnr_values.append(channel_dict['pnr'])

            # Determine fluoro vs scatter vs time channels
            # Null channels are excluded from any category.
            # NOTE: We save the indices here, not the channel numbers.
            if channel_label in self.null_channels:
                pass
            elif channel_label.lower()[:4] not in ['fsc-', 'ssc-', 'time']:
                self.fluoro_indices.append(n - 1)
            elif channel_label.lower()[:4] in ['fsc-', 'ssc-']:
                self.scatter_indices.append(n - 1)
            elif channel_label.lower() == 'time':
                self.time_index = n - 1

                # Note: The time channel is scaled by the timestep (if present),
                # but should not be scaled by any gain value present in PnG.
                # It seems common for cytometers to include a gain value for the
                # time channel that matches either the fluoro channels or the
                # timestep keyword value. Not sure why they do this, but it
                # makes no sense to have an amplifier gain on the time data.
                # Here, we set any time gain to 1.0.
                channel_dict['png'] = 1.0

        if only_text:
            self.events = None
        else:
            # Parse DATA segment (returns a flat list of event data)
            self.events = self.__parse_data(
                current_offset,
                data_start,
                data_stop,
                self.text
            )

        self._fh.close()

    def __repr__(self):
        if hasattr(self, 'name'):
            name = self.name
        else:
            name = "Unread FCS data"

        return '%s(%s)' % (self.__class__.__name__, name)

    def __read_bytes(self, offset, start, stop):
        """Read in bytes from start to stop inclusive."""
        pass

    def __parse_header(self, offset):
        """
        Parse the FlowData FCS file at the offset (supporting multiple
        data segments in a file
        """
        pass

    def __parse_text(self, offset, start, stop):
        """return parsed text segment of FCS file"""
        pass

    def __parse_analysis(self, offset, start, stop):
        """return parsed analysis segment of FCS file"""
        pass

    def __parse_data(self, offset, start, stop, text):
        """
        Return array of data segment of FCS file
        """
        pass

    def __calc_data_item_count(self, start, stop, data_type_size):
        # calculate how much data to read in.
        pass

    def __parse_int_data(
            self,
            offset,
            start,
            stop,
            bit_width_lut,
            max_range_lut,
            order
    ):
        """Parse out and return integer list data from FCS file"""
        pass

    def __extract_var_length_int(self, bit_width_by_channel, max_range_by_channel, 
                                 offset, order, start, stop):
        pass

    def __parse_non_int_data(self, offset, start, stop, data_type, order):
        """Parse out and return float or ASCII list data from FCS file"""
        pass

    @staticmethod
    def __parse_pairs(text):
        """return key/value pairs from a delimited string"""
        pass

    @staticmethod
    def __format_integer(b):
        """return binary format of an integer"""
        pass

    def __extract_channel_metadata(self):
        """
        Returns a dictionary of channels, with key as channel number
        and value is a dictionary of the PnN and PnS text
        """
        pass

    def as_array(self, preprocess=True):
        """
        Retrieve the event data list as a 2-D NumPy array. Pre-processing is
        applied if requested and includes applying gain, log, and time scaling
        as necessary.

        :param preprocess: Boolean for whether to apply gain, log, and  time
            scaling as necessary according the FCS metadata (default is True).

        :return: NumPy array of 2-D event data
        """
        pass

    def write_fcs(self, filename, metadata=None):
        """
        Export FlowData instance as a new FCS file.

        By default, the output FCS file will include the $cyt, $date, and $spill
        keywords (and values) from the FlowData instance. To exclude these keys,
        specify a custom `metadata` dictionary (including an empty dictionary for
        the bare minimum metadata). Note: Any critical keywords related to the
        interpretation of the event data are defined and set internally,
        overriding those in the provided `metadata` dictionary. These keywords
        include: PnB, PnE, and PnG.

        :param filename: name of exported FCS file
        :param metadata: an optional dictionary for adding metadata keywords/values
        :return: None
        """
        pass
