import math
from collections import Counter
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori
import pandas as pd


# =========================
# Cấu trúc FP-Tree + node-link
# =========================
class FPNode:
    def __init__(self, item, parent):
        self.item = item
        self.count = 0
        self.parent = parent
        self.children = {}
        self.node_link = None


class FPTree:
    def __init__(self):
        self.root = FPNode(None, None)
        # header: item -> [support_count, first_node]
        self.header = {}

    def add_transaction(self, items, count=1):
        cur = self.root
        for i in items:
            if i in cur.children:
                cur.children[i].count += count
                cur = cur.children[i]
            else:
                node = FPNode(i, cur)
                node.count = count
                cur.children[i] = node
                # móc node-link
                head = self.header[i][1]
                if head is None:
                    self.header[i][1] = node
                else:
                    while head.node_link:
                        head = head.node_link
                    head.node_link = node
                cur = node


# =========================
# In cây dạng nhánh Unicode
# =========================
def print_tree_unicode(tree: FPTree):
    """In FP-Tree dạng cây với nhánh '├──'/'└──' y như ví dụ."""

    def walk(node, prefix="", is_last=True):
        if node.item is None:
            print("root")
        else:
            connector = "└── " if is_last else "├── "
            print(prefix + connector + f"{node.item}:{node.count}")
        children = list(node.children.values())
        for i, child in enumerate(children):
            next_prefix = prefix + ("    " if is_last else "│   ")
            walk(child, next_prefix, i == len(children) - 1)

    print("\n===== FP-Tree (Unicode) =====")
    walk(tree.root)


# =========================
# CPB, Conditional tree, Mining
# =========================
def conditional_pattern_base(tree: FPTree, item):
    cpb = []
    node = tree.header[item][1]
    while node:
        cnt = node.count
        prefix = []
        parent = node.parent  # di nguoc len tu node cha
        while parent and parent.item is not None:
            prefix.append(parent.item)
            parent = parent.parent
        prefix.reverse()
        if prefix:
            cpb.append((prefix, cnt))
        node = node.node_link  # chuyen con tro sang node ke tiep
    return cpb


def build_conditional_tree(cpb, min_sup_count):
    counter = Counter()
    for prefix, cnt in cpb:
        for i in prefix:
            counter[i] += cnt
    filtered = {i: c for i, c in counter.items() if c >= min_sup_count}
    if not filtered:
        return None

    cond_tree = FPTree()
    for i, c in filtered.items():
        cond_tree.header[i] = [c, None]  # cập nhật header của cây

    for prefix, cnt in cpb:
        valid = [i for i in prefix if i in filtered]
        valid.sort(key=lambda i: (-filtered[i], i))  # -support, alphabet
        if valid:
            cond_tree.add_transaction(valid, count=cnt)
    return cond_tree


def mine_tree(tree: FPTree, prefix, min_sup_count, target_len=None):
    patterns = []
    # duyệt bottom-up
    header_items = sorted(tree.header.items(), key=lambda x: (x[1][0], x[0]))
    for item, (support, head) in header_items:
        new_itemset = prefix + [item]
        patterns.append((new_itemset, support))

        cpb = conditional_pattern_base(tree, item)
        if cpb:
            cond_tree = build_conditional_tree(cpb, min_sup_count)
            if cond_tree:
                patterns.extend(mine_tree(cond_tree, new_itemset, min_sup_count, target_len))
    return patterns


# =========================
# FP-Growth ( in FP-Tree Unicode)
# =========================
def fp_growth(transactions, min_sup=0.5, target_len=None, show_steps=True, print_all_tx=True):
    min_sup_count = math.ceil(min_sup * len(transactions))

    # Quét tần suất
    counter = Counter()
    for transaction in transactions:
        counter.update(set(transaction))
    L1 = {i: c for i, c in counter.items() if c >= min_sup_count}
    print("Những phần tử thỏa mãn :  ", L1)

    # Sắp item theo -support, alphabet
    L1_order = sorted(L1.items(), key=lambda kv: (-kv[1], kv[0]))
    print("\nCác phần tử được sắp xếp theo thứ tự giảm dần : ", L1_order)

    order = [i for i, _ in L1_order]
    pos = {i: idx for idx, i in enumerate(order)}

    # Sắp từng giao dịch chung prefix
    ordered_tx = []
    for transaction in transactions:
        ft = [i for i in transaction if i in L1]
        ft.sort(key=lambda i: pos[i])
        if ft:
            ordered_tx.append(ft)

    print("\n===== Giao dịch sau khi được sắp xếp =====")
    for idx, ft in enumerate(ordered_tx, start=1):
        print(f"T{idx} --> {ft}")

    # Xây FP-Tree gốc
    tree = FPTree()
    for i, cnt in L1_order:
        tree.header[i] = [cnt, None]
    for t in ordered_tx:
        tree.add_transaction(t)

    # In FP-Tree đúng định dạng Unicode

    print_tree_unicode(tree)

    # Khai thác
    frequent_patterns = mine_tree(tree, [], min_sup_count, target_len=target_len)

    if show_steps:
        print("\n===== Frequent patterns (itemset: support) =====")
        for itemset, support in sorted(frequent_patterns, key=lambda x: (-x[1], len(x[0]), x[0])):
            print(f"{itemset}: {support}")

    return frequent_patterns, tree, min_sup_count


# =========================
# So sánh với Apriori
# =========================
def compare_with_apriori(transactions, frequent_patterns, min_sup=0.5, target_len=None, show_top=0):
    print("============ THUẬT TOÁN APIORI ============")
    te = TransactionEncoder()  # Bộ mã hóa giao dịch -> dạng ma trận
    te_ary = te.fit(transactions).transform(transactions)
    df = pd.DataFrame(te_ary, columns=te.columns_)  # Tạo DataFrame dạng one-hot

    ap = apriori(df, min_support=min_sup, use_colnames=True)
    if target_len is not None:
        ap = ap[ap["itemsets"].map(lambda s: len(s) == target_len)]

    #  Chuyển support tỉ lệ → support_count và sắp xếp giảm dần
    ap["support_count"] = (ap["support"] * len(transactions)).round().astype(int)
    ap = ap.sort_values(by=["support_count"], ascending=[False])

    #  In kết quả Apriori (toàn bộ )
    pd.set_option("display.max_rows", None)  # hiển thị tất cả các hàng
    pd.set_option("display.max_colwidth", None)  # không cắt nội dung cột
    print(ap)

    #  Chuyển kết quả FP-Growth thành map để so sánh (itemset -> count)
    fp_map = {tuple(sorted(items)): cnt for items, cnt in frequent_patterns}
    if target_len is not None:
        fp_map = {k: v for k, v in fp_map.items() if len(k) == target_len}

    # Chuyển kết quả Apriori thành map (itemset -> count)
    ap_map = {tuple(sorted(list(s))): cnt
              for s, cnt in zip(ap["itemsets"], ap["support_count"])}

    #  So sánh hai thuật toán: số lượng, độ trùng, khác biệt
    print("\n== SO ĐỘ KHỚP FP-GROWTH vs APRIORI ==")
    print("Số tập FP:", len(fp_map), "| Số tập Apriori:", len(ap_map))
    print("Trùng hoàn toàn:", fp_map == ap_map)

    only_fp = [list(k) for k in (fp_map.keys() - ap_map.keys())]
    only_ap = [list(k) for k in (ap_map.keys() - fp_map.keys())]
    print("Chỉ có ở FP:", only_fp if only_fp else "(none)")
    print("Chỉ có ở Apriori:", only_ap if only_ap else "(none)")


# =========================
# Đọc dữ liệu từ CSV
# =========================
def read_transactions_from_csv(file_path):
    # Đọc file có header
    df = pd.read_csv(file_path)

    # Chuẩn hóa dữ liệu
    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True).dt.date  # "21-07-2015" -> date
    df['itemDescription'] = (
        df['itemDescription'].astype(str).str.strip().str.lower()
    )
    df = df.dropna(subset=['Member_number', 'Date', 'itemDescription'])

    # Gộp theo (Member_number, Date) => 1 giỏ hàng
    # Dùng set để loại trùng item trong cùng giao dịch (nếu có)
    transactions = (
        df.groupby(['Member_number', 'Date'])['itemDescription']
          .apply(lambda s: sorted(set(s)))
          .tolist()
    )

    print(f"Đã xây {len(transactions)} giao dịch/basket từ file: {file_path}")
    return transactions


# =========================
# MAIN
# =========================
if __name__ == "__main__":

    csv_file = "Groceries_dataset.csv"
    transactions = read_transactions_from_csv(csv_file)
    if transactions is None or len(transactions) == 0:
        print("❌ Không thể tiếp tục. Vui lòng kiểm tra file CSV!")
        exit(1)
    # transactions = [
    #     ["Sữa", "Bánh mì", "Trứng"],
    #     ["Sữa", "Trứng", "Táo"],
    #     ["Sữa", "Bánh mì", "Bỉm"],
    #     ["Bánh mì", "Trứng"],
    #     ["Sữa", "Bánh mì", "Trứng", "Bỉm"],
    #     ["Trứng", "Táo"],
    #     ["Sữa", "Bánh mì", "Táo", "Bỉm"],
    #     ["Sữa", "Bánh mì", "Trứng"]
    # ]

    print("============ THUẬT TOÁN FP-GROWTH ============")
    frequent_patterns, tree, min_sup_count = fp_growth(
        transactions,
        min_sup=0.01,
        target_len=None,
        show_steps=False,
        print_all_tx=False
    )

    compare_with_apriori(transactions, frequent_patterns, min_sup=0.01, target_len=None, show_top=0)