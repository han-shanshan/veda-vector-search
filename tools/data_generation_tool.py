import math
import numpy as np

np.random.seed(10)   #  , 6, 8, 11, 11, 23, 97, 147, 168, 529, 1145, 1203, 6674, 36780, 124395]
# np.random.seed(999)

class FakeDataTool:
    def __init__(self):
        pass

    def arrange_ids(self, abs_areas, batch_size=10, kwargs=None):
        data = list(set().union(*abs_areas.values()))
        data_size = len(data)
        sizes = self.get_sizes_in_distribution(num_groups=len(abs_areas.keys()), data_size=data_size, kwargs=kwargs)
        sorted_keys_parent_first = sorted(list(abs_areas.keys()), key=lambda x: len(x), reverse=False)
        allocation_type = kwargs.get('allocation_type')
        if allocation_type == "random":
            np.random.shuffle(sizes)
        elif allocation_type == "big_children":
            sizes = sorted(sizes, reverse=False)
        elif allocation_type == "big_parents":
            sizes = sorted(sizes, reverse=True)
        else:
            raise ValueError(f"Unimplemented: {allocation_type}")
        print(f"sizes: {len(sizes)} {sizes}")

        return FakeDataTool.allocating_data_according_to_sizes(batch_size, data, sizes, sorted_keys_parent_first)

    @staticmethod
    def allocating_data_according_to_sizes(batch_size, data, sizes, sorted_keys_parent_first):
        idx = 0
        start_pos = 0
        new_abs_areas = {}
        for i in range(0, len(sizes), batch_size):  # Process data in batches
            end_pos = i + batch_size
            if end_pos > len(sizes):
                end_pos = len(sizes)
            batch_sizes = sizes[i:end_pos]
            np.random.shuffle(batch_sizes)
            for size in batch_sizes:
                new_abs_areas[sorted_keys_parent_first[idx]] = set(data[start_pos:start_pos + size])
                if len(new_abs_areas[sorted_keys_parent_first[idx]]) == 0:
                    del new_abs_areas[sorted_keys_parent_first[idx]]
                # print(f"area {sorted_keys_parent_first[idx]}: {len(new_abs_areas[sorted_keys_parent_first[idx]])}")
                start_pos += size
                idx += 1
        return new_abs_areas

    @staticmethod
    def get_sizes_in_distribution(num_groups, data_size, kwargs):
        distribution_type = kwargs.get('distribution')
        if distribution_type == 'normal':
            mu = kwargs.get('mu')  # Mean group size
            sigma = kwargs.get('sigma')  # Standard deviation
            sizes = np.random.normal(mu, sigma, num_groups)
        elif distribution_type == 'zipf':
            a = kwargs.get('zipf_param')  # Zipf parameter (a > 1)
            sizes = np.random.zipf(a, num_groups)
        else:
            raise ValueError(f"Unimplemented distribution_type: {distribution_type}")
        sizes = np.abs(sizes)  # Ensure no negative sizes
        sizes = sizes * (data_size / sum(sizes))  # Scale to match total numbers
        sizes = [math.ceil(x) for x in sizes]
        return sizes
