from typing import Any, Optional, Tuple, List, Dict, Iterator, Sequence
from concepts.dsl.dsl_types import BOOL
from concepts.dsl.expression import ValueOutputExpression, NotExpression, AndExpression, AssignExpression, ConstantExpression, Expression, VariableExpression
from concepts.pdsketch.operator import Effect, OperatorApplicationExpression
import concepts.pdsketch as pds
from kdm.domains import get_calvin_domain_file, get_domain_file_dir
import concepts.dsl.expression as E


class TimedLiteral:
    def __init__(self, name, value, start_time, end_time, type):
        """
        "An atomic fact p(X) is a predicate p evaluated on object tuple X = 〈x1, ..., xk〉 that evaluates to true. A
        literal is a fact or a negated fact." from pddl-stream

        :param name:
        :param value:
        :param start_time:
        :param end_time:
        """

        assert type in ['pre', 'not(eff)', 'eff']
        self.name = name
        self.value = bool(value)
        self.start_time = start_time
        self.end_time = end_time
        self.type = type

    def __repr__(self):
        name = "-".join(self.name)
        return f"TimedLiteral({name} | {self.value} | {self.type} | {self.start_time} --> {self.end_time})"

    def serialize(self):
        # Convert the object to a dictionary format that is serializable
        return {
            'name': self.name,
            'value': self.value,
            'start_time': self.start_time,
            'end_time': self.end_time,
            'type': self.type
        }


def check_literal_in_literals(literal, literals):
    for l in literals:
        if l.name == literal.name and l.value == literal.value:
            return True
    return False


def make_simple_effects_expressions(goal_expression: ValueOutputExpression, side_effects: Sequence[Effect]) -> ValueOutputExpression:
    all_sub_expressions = [goal_expression]
    for effect in side_effects:
        assign_expr = effect.assign_expr
        assert isinstance(assign_expr, AssignExpression)
        assert isinstance(assign_expr.value, ConstantExpression)
        assert assign_expr.value.constant.dtype == BOOL

        value = assign_expr.value.constant.item()

        if bool(value):
            all_sub_expressions.append(assign_expr.predicate)
        else:
            all_sub_expressions.append(NotExpression(assign_expr.predicate))

    return AndExpression(*all_sub_expressions)


def extract_predicate_expressions(expression):
    expressions = []
    if isinstance(expression, AndExpression):
        for sub_expression in expression.arguments:
            if isinstance(sub_expression, AndExpression):
                for sub_sub_expression in sub_expression.arguments:
                    assert not isinstance(sub_sub_expression, AndExpression)
                    expressions.append(sub_sub_expression)
            else:
                expressions.append(sub_expression)
    return expressions


def get_grounded_expression_string(expression, argument_dict):
    arg_strs = []
    for arg_name, arg_value in argument_dict.items():
        if arg_name in argument_dict:
            arg_strs.append(arg_value)
    arg_str = ", ".join(arg_strs)
    arg_str = "(" + arg_str + ")"
    expression_str = expression.function.name + arg_str
    return expression_str


def split_expression_and_label(expression, argument_dict):
    if isinstance(expression, NotExpression):
        expressions = expression.arguments
        assert len(expressions) == 1
        expression = expressions[0]
        label = False
    else:
        label = True
    expression_str = get_grounded_expression_string(expression, argument_dict)
    return expression_str, label


def extract_fluent_identifier_from_expression(expr: E.Expression, variable_mapping: Dict[str, str]) -> str:
    if isinstance(expr, E.FunctionApplicationExpression):
        all_arguments_variable = True
        arguments = list()
        for arg in expr.arguments:
            if isinstance(arg, E.VariableExpression):
                if arg.name not in variable_mapping:
                    raise RuntimeError(f'Variable {arg.name} is not in the variable mapping {variable_mapping}.')
                arguments.append(variable_mapping[arg.name])
            elif isinstance(arg, E.ObjectConstantExpression):
                arguments.append(arg.name)
            else:
                all_arguments_variable = False
                break
        if all_arguments_variable:
            return expr.function.name, *arguments
    raise RuntimeError(f'Invalid expression {expr}.')


def split_simple_bool(expr: E.Expression, initial_negated: bool = False) -> Tuple[Optional[E.FunctionApplicationExpression], bool]:
    """
    If the expression is a simple Boolean expression (see :func:`is_simple_bool`),
    it returns the feature definition and a boolean indicating whether the expression is negated.
    This function is a duplicate as :func:`concepts.pdsketch.predicate.split_simple_bool` but we removed the check for
        the function being a state variable here.

    Args:
        expr (Expression): the expression to be checked.
        initial_negated (bool, optional): whether outer context of the feature expression is a negated function.

    Returns:
        a tuple of the feature application and a boolean indicating whether the expression is negated.
        The first element is None if the feature is not a simple Boolean feature application.
    """
    if isinstance(expr, E.FunctionApplicationExpression):
        return expr, initial_negated
    if isinstance(expr, E.BoolExpression) and expr.bool_op is E.BoolOpType.NOT:
        return split_simple_bool(expr.arguments[0], not initial_negated)
    return None, initial_negated


# ======================================================================================================================

def format_regression_rule(rule, tmp_fix_for_transit_cont=False, tmp_fix_grasp_place=False):
    """

    :param rule:
    :param tmp_fix_for_transit_cont: remove attach and detach from the rule
    :param tmp_fix_grasp_place: replace grasp-from with grasp and place-to with place
    :return:
    """

    # replace (:mechanism with (:regression
    rule = rule.replace("(:mechanism", "(:regression")

    # replace :effect with :goal
    # TODO(Jiayuan Mao): maybe we can just extract the first item as the goal.
    # This should probably be done in the post processing step after loading the rules.
    rule = rule.replace(":effect", ":goal (and )\n :side-effect")

    # find the line with :parameters
    # the line should start with :parameters and end with "\n"
    lines = rule.split("\n")
    for i, line in enumerate(lines):
        if ":parameters" in line:
            # find the position of "(" in the line
            start = line.find("(")
            # add "?r - robot" to the parameters
            line = line[:start] + "(?r - robot " + line[start + 1:]
            lines[i] = line
            break
    rule = "\n".join(lines)

    # find the lines that start with ":body (then\n" and end with ")\n"
    # for each line in :body, add [[specialize="sampler"]] before the action

    # TODO: if the primitives are in the same line, convert them to multiple lines
    # e.g., """   (grasp-from ?block ?table) (move ?block)\n""" should be converted to
    #       """   (grasp-from ?block ?table)
    #             (move ?block)\n"""

    start = rule.find(":body (then\n")
    # start_after = start + len(":body (then\n")
    end = rule.find(" )\n", start)
    body = rule[start:end]
    primitives = body.split("\n")
    new_primitives = []
    for pi, line in enumerate(primitives):
        if "(" not in line:
            new_primitives.append(line)
            continue
        if ":body (then" in line:
            new_primitives.append(line)
            continue

        if tmp_fix_grasp_place:
            line = line.replace("grasp-from", "grasp")
            line = line.replace("place-to", "place")

        # NB(Jiayuan Mao): bug fix to patch the body items in the regression rules.
        for primitive_action in ['move', 'grasp', 'place', 'transit-cont', 'transit', 'wait']:
            if f'({primitive_action} ' in line:
                line = line.replace(f'({primitive_action} ', f'({primitive_action} ?r ')

        # add [[specialize="sampler"]] before the first "("
        # add ... before the last ")"
        p_start = line.find("(")
        p_end = line.rfind(")")

        if tmp_fix_for_transit_cont:
            primitve_action = line[p_start + 1:p_end]
            if "attach" in primitve_action or "detach" in primitve_action:
                continue

        new_primitives.append(line[:p_start] + "[[specialize=\"sampler\"]]" + line[p_start:p_end] + " ..." + line[p_end:])
    body = "\n".join(new_primitives)
    rule = rule[:start] + body + rule[end:]

    # TODO: separate :goal and :side-effect

    return rule


def format_regression_rules(regression_rules_path, tmp_fix_for_transit_cont, tmp_fix_grasp_place, verbose=True):

    rules = []
    with open(regression_rules_path, 'r') as f:
        rule = ""
        for line in f:
            # print(line)
            if line == "\n":
                continue
            # begin a new rule
            if "(:mechanism" in line[:11]:
                rule = line
            # end a rule
            elif ")" == line[0]:
                rule += line
                rules.append(rule)
                rule = ""
            else:
                if rule:
                    rule += line
                else:
                    continue

    for ri, rule in enumerate(rules):
        rules[ri] = format_regression_rule(rule, tmp_fix_for_transit_cont, tmp_fix_grasp_place)

    if verbose:
        for ri, rule in enumerate(rules):
            print("=====================================")
            print(f"Rule {ri}:")
            print(rule)

    return rules


def add_llm_rules_to_domain(domain, rules, verbose=False):
    for rule in rules:
        if verbose:
            print("-"*20)
        try:
            domain.incremental_define(rule)
            if verbose:
                print(f"Added rule: {rule}")
        except Exception as e:
            print(e)
            print(f"Failed to add rule: {rule}")
            import pdb; pdb.set_trace()


def build_domain_with_llm_rules(version, regression_rules_path,
                                tmp_fix_for_transit_cont=False, tmp_fix_grasp_place=False, verbose=False):
    rules = format_regression_rules(regression_rules_path, tmp_fix_for_transit_cont, tmp_fix_grasp_place, verbose)
    domain = pds.load_domain_file(get_calvin_domain_file(version=version), domain_file_paths=[get_domain_file_dir()])
    add_llm_rules_to_domain(domain, rules, verbose)
    return domain