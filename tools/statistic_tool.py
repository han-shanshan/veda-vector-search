class StatisticTool:
    _instance = None

    def __new__(cls, *args, **kwards):
        if not cls._instance:
            cls._instance = super(StatisticTool, cls).__new__(cls, *args, **kwards)
        return cls._instance

    def __init__(self):
        if not hasattr(self, 'callback_result_list') and not hasattr(self, 'num_of_big_indices_used_list') \
                and not hasattr(self, 'filter_time_list'):
            self.callback_result_list = []
            self.num_of_big_indices_used_list = []
            self.filter_time_list = []
            self.query_time_list = []
            self.checked_percentage_list = []

    @staticmethod
    def plot_abs_areas(abs_areas):
        print(f"Exclusive lattice: ")
        for k in abs_areas.keys():
            print(f"    {k}: {len(abs_areas[k])}")

    @staticmethod
    def print_idx_info(idx_info):
        print(f"Data groups: ")
        for k in idx_info.keys():
            print(f"    {k}: {idx_info[k]}")

    @staticmethod
    def print_query_plan(query_plan):
        print(f"Query plan: ")
        for k in query_plan.keys():
            if len(k) == 1:
                print(f"    {k}: {query_plan[k]}")

    @staticmethod
    def print_full_query_plan(query_plan):
        print(f"Query plan: ")
        for k in query_plan.keys():
            # if len(k) == 1:
            print(f"    {k}: {query_plan[k]}")

    @staticmethod
    def evaluate_abs_areas(lattice, threshold):
        print(f"Exclusive lattice: ")
        counter = 0
        max_layers = 0
        for k in lattice.keys():
            if len(lattice[k]) > threshold:
                counter += 1
            if len(k) > max_layers:
                max_layers = len(k)
        print(f"    threshold: {threshold}, total # of areas: {len(lattice)}; above threshold: {counter}; max_layers = {max_layers}")

    def initiate_lists(self):
        self.callback_result_list = []
        self.num_of_big_indices_used_list = []
        self.filter_time_list = []
        self.query_time_list = []
        self.checked_percentage_list = []

    def get_callback_result_list(self):
        return self.callback_result_list

    def get_checked_percentage_list(self):
        return self.checked_percentage_list

    def get_filter_time_list(self):
        return self.filter_time_list

    def get_query_time_list(self):
        return self.query_time_list

    def get_num_of_big_indices_used_list(self):
        return self.num_of_big_indices_used_list

    def get_filter_time_counter(self):
        return len(self.filter_time_list)

    def get_query_time_counter(self):
        return len(self.query_time_list)

    def get_callback_counter(self):
        return len(self.callback_result_list)

    def get_checked_percentage_counter(self):
        return len(self.checked_percentage_list)

    def get_num_of_big_indices_used_list_counter(self):
        return len(self.num_of_big_indices_used_list)

    def add_a_callback_result(self, callback_result: float):
        self.callback_result_list.append(callback_result)

    def add_checked_percentage(self, checked_percentage: float):
        self.checked_percentage_list.append(checked_percentage)

    def add_a_big_idx_counter(self, big_idx_counter: int):
        self.num_of_big_indices_used_list.append(big_idx_counter)

    def add_filter_time(self, add_filter_time):
        self.filter_time_list.append(add_filter_time)

    def add_query_time(self, query_time):
        self.query_time_list.append(query_time)

    def get_avg_callback(self):
        return sum(self.callback_result_list) / len(self.callback_result_list)

    def get_avg_checked_percentage(self):
        return sum(self.checked_percentage_list) / len(self.checked_percentage_list)

    def get_avg_big_idx_counter(self):
        return sum(self.num_of_big_indices_used_list) / len(self.num_of_big_indices_used_list)

    def get_avg_filter_time(self):
        return sum(self.filter_time_list) / self.get_filter_time_counter()

    def get_avg_query_time(self):
        return sum(self.query_time_list) / self.get_query_time_counter()

    def print_statistical_results(self):
        if len(self.get_callback_result_list()) > 0:
            print(f"    avg callback: {self.get_avg_callback()}, counter = {self.get_callback_counter()},"
                  f"    {self.get_callback_result_list()}")
        if len(self.checked_percentage_list) > 0:
            print(f"    checked percentage list = {self.get_checked_percentage_counter()}, "
                  f"avg = {self.get_avg_checked_percentage()}, {self.get_checked_percentage_list()}")
            print(f"    avg reduced check = {1 - self.get_avg_checked_percentage()}")
        if len(self.num_of_big_indices_used_list) > 0:
            print(f"    avg # of big indices used: {self.get_avg_big_idx_counter()}, "
                  f"{self.get_num_of_big_indices_used_list()}, "
                  f"{self.get_num_of_big_indices_used_list_counter()}")
        if self.get_filter_time_counter() > 0:
            print(f"    avg # filter time: {self.get_avg_filter_time()}s")
            print(f"    total filter time: {sum(self.get_filter_time_list())}s, ")
            print(f"    avg # filter time: {self.get_avg_filter_time()}s, {self.get_filter_time_counter()}, "
                  f"{self.get_filter_time_list()}")

        if self.get_query_time_counter() > 0:
            print(f"    {self.get_query_time_counter()} queries, "
                  f"Avg time per query: {self.get_avg_query_time() * 1000:.3f}ms")
            # l = [1000 * x for x in self.get_query_time_list()]
            # print(l)
